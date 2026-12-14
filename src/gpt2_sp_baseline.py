"""One random-init native GPT-2 / SP / torch AdamW learning check.

Uses frozen assets and existing tested SP primitives. No muP/Muon dependency,
hyperparameter search, multi-model queue, or confirmation scoring.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import gc, hashlib, json, shutil, time
import numpy as np
import torch
from tokenizers import Tokenizer

if 'GPT2PilotConfig' not in globals():
    from gpt2_gpu_pilot import (GPT2PilotConfig, FrozenData, digest_file, sync_file,
        new_state, update_once, evaluate, save_checkpoint, restore_checkpoint,
        check_gpt2_contract, check_accumulation, check_resume, resolve_precision)
if 'sentence_log_probs' not in globals():
    from evaluate_gpt2_pilot import sentence_log_probs, check_scorers, BLIMP_EVAL_IDS, state_digest
if 'gpt2_dependency_provenance' not in globals():
    from gpt2_project import gpt2_dependency_provenance


@dataclass(frozen=True)
class GPT2SPBaselineConfig:
    width: int = 768
    layers: int = 12
    init_seed: int = 11
    epochs: int = 3
    learning_rate: float = 3e-4
    weight_decay: float = .01
    warmup_updates: int = 100
    minimum_lr_ratio: float = .1
    micro_batch_size: int = 4
    clip_norm: float = 1.
    precision: str = 'bf16'
    device: str = 'cuda'
    eval_every: int = 244
    checkpoint_every: int = 244
    grammar_batch_size: int = 8
    # Only local verification uses reduced architecture/data/update counts.
    verification_only: bool = False
    verification_steps: int | None = None
    validation_blocks_per_pool: int | None = None


def baseline_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def baseline_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def baseline_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    temporary.replace(path)


class SPMonitorAssets:
    def __init__(self, project_root, asset_root):
        project_root, asset_root = Path(project_root), Path(asset_root)
        report = json.loads((asset_root/'asset_report.json').read_text())
        self.tokenizer = Tokenizer.from_file(str(asset_root/'tokenizer.json'))
        assert digest_file(asset_root/'tokenizer.json') == report['tokenizer_sha256']
        self.bos = report['special_token_ids']['<|bos|>']
        self.pad = report['special_token_ids']['<|pad|>']
        self.context = report['config']['context_length']
        self.hashes, self.items = {}, {}
        declared = {r['UID']: r for r in json.loads((project_root/'data/raw/blimp/manifest.json').read_text())['files']}
        for uid in BLIMP_EVAL_IDS:
            raw = project_root/f'data/raw/blimp/{uid}.jsonl'
            split = project_root/f'data/processed/blimp/{uid}_split.json'
            assert digest_file(raw) == declared[uid]['sha256']
            partition = json.loads(split.read_text())
            monitor, confirmation = partition['monitor'], partition['confirmation']
            assert len(monitor) == 200 and len(confirmation) == 800
            assert len(set(map(str, monitor + confirmation))) == 1000
            by_id = {str(r['pairID']): r for r in map(json.loads, raw.read_text(encoding='utf-8').splitlines())}
            # No confirmation examples are selected or passed to the scorer.
            self.items[uid] = [by_id[str(i)] for i in monitor]
            self.hashes[uid] = {'raw': digest_file(raw), 'split': digest_file(split)}


@torch.no_grad()
def baseline_monitor(state, assets, cfg, device):
    result, items = [], []
    for uid, rows in assets.items.items():
        sentences = [s for row in rows for s in [row['sentence_good'], row['sentence_bad']]]
        scores, lengths = sentence_log_probs(state['model'], assets.tokenizer, sentences,
            assets.bos, assets.pad, assets.context, device, state['precision'], cfg.grammar_batch_size)
        margins = scores[::2] - scores[1::2]
        result.append({'UID': uid, 'split': 'monitor', 'pairs': len(rows),
            'accuracy': float((margins > 0).mean()), 'mean_margin': float(margins.mean()),
            'ties': int((margins == 0).sum()), 'sentences_over_context': int((lengths > assets.context).sum())})
        for i, row in enumerate(rows):
            items.append({'UID': uid, 'pairID': str(row['pairID']), 'split': 'monitor',
                'good_logp': float(scores[2*i]), 'bad_logp': float(scores[2*i+1]),
                'margin': float(margins[i]), 'correct': bool(margins[i] > 0)})
    return result, items


def run_gpt2_sp_baseline(project_root, asset_root, local_root,
                         run_name='sp_gpt2_w768_mix_init11_3ep_baseline_v1',
                         cfg=None, code_hashes=None):
    cfg = cfg or GPT2SPBaselineConfig()
    assert cfg.epochs == 3 and 0 < cfg.micro_batch_size < 32 and 32 % cfg.micro_batch_size == 0
    assert cfg.eval_every > 0 and cfg.checkpoint_every > 0
    if not cfg.verification_only:
        assert (cfg.width, cfg.layers) == (768, 12)
        assert cfg.verification_steps is None and cfg.validation_blocks_per_pool is None
    data = FrozenData(asset_root)
    assert data.context == 128 and data.global_batch == 32
    if not cfg.verification_only:
        assert data.report['asset_id'] == '64ea3c4d8ad0395e'
        assert data.updates_per_epoch == 1220 and data.cfg['vocab_size'] == 8192
    assert data.orders['mix'].shape[0] >= cfg.epochs
    steps = cfg.verification_steps if cfg.verification_only and cfg.verification_steps is not None else cfg.epochs*data.updates_per_epoch
    pilot_cfg = GPT2PilotConfig(width=cfg.width, layers=cfg.layers, init_seed=cfg.init_seed,
        order='mix', steps=steps, micro_batch_size=cfg.micro_batch_size,
        healthcheck_sequences=min(32, 2*cfg.micro_batch_size), learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay, warmup_updates=cfg.warmup_updates,
        minimum_lr_ratio=cfg.minimum_lr_ratio, clip_norm=cfg.clip_norm,
        precision=cfg.precision, device=cfg.device, eval_every=cfg.eval_every,
        checkpoint_every=cfg.checkpoint_every, eval_blocks_per_pool=cfg.validation_blocks_per_pool)
    assert 4 <= steps <= data.orders['mix'].size
    device = torch.device(cfg.device); precision = resolve_precision(pilot_cfg, device)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
    assets = SPMonitorAssets(project_root, asset_root)
    fingerprint = {'config': asdict(cfg), 'effective_training': asdict(pilot_cfg),
        'asset_id': data.report['asset_id'], 'code_hashes': code_hashes,
        'dependency': gpt2_dependency_provenance(), 'monitor_hashes': assets.hashes,
        'torch': str(torch.__version__), 'cuda_build': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'precision': precision, 'scheme': 'sp_adamw', 'hidden_storage': 'native GPT2 Conv1D',
        'phase': 'sp_three_epoch_learning_check', 'lr_selection': 'fixed, no tuning'}
    fingerprint['sha256'] = baseline_hash(fingerprint)
    output = Path(project_root)/'runs/gpt2_project_v2/sp_baseline'/run_name
    work = Path(local_root)/run_name
    output.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)
    if (output/'summary.json').exists():
        previous = json.loads((output/'summary.json').read_text())
        assert previous['fingerprint'] == fingerprint, 'Run settings changed; choose a new RUN_NAME'
        print('Already complete:', output, flush=True)
        return previous
    if (output/'metadata.json').exists():
        assert json.loads((output/'metadata.json').read_text())['fingerprint'] == fingerprint, 'Run settings changed; choose a new RUN_NAME'
    checks_path = output/'checks.json'
    if checks_path.exists():
        checks = json.loads(checks_path.read_text())
        assert checks['status'] == 'PASS' and checks['fingerprint_sha256'] == fingerprint['sha256']
    else:
        checks = {'status': 'PASS', 'fingerprint_sha256': fingerprint['sha256']}
        for name, operation in [('contract', lambda: check_gpt2_contract(pilot_cfg, data, device, precision)),
            ('accumulation', lambda: check_accumulation(pilot_cfg, data, device, precision)),
            ('resume', lambda: check_resume(pilot_cfg, data, device, precision, work, fingerprint))]:
            print('Checking', name, flush=True); checks[name] = operation()
            gc.collect()
            if device.type == 'cuda': torch.cuda.empty_cache()
        baseline_json(checks_path, checks)
    state = new_state(pilot_cfg, data, device, precision)
    initial_hash = state_digest(state['model'])
    baseline_json(output/'metadata.json', {'fingerprint': fingerprint,
        'initial_state_sha256': initial_hash, 'parameters': sum(p.numel() for p in state['model'].parameters()),
        'model_config': state['model_config'], 'optimizer': {'class': 'torch.optim.AdamW', 'betas': [.9, .95], 'eps': 1e-8},
        'full_part1_complete': False, 'confirmation_evaluated': False})
    baseline_json(output/'architecture_audit.json', state['architecture_audit'])
    train, metrics = [], []
    latest = work/'latest.pt'
    if (output/'latest.pt').exists():
        shutil.copyfile(output/'latest.pt', latest); restore_checkpoint(state, latest, fingerprint)
        for name, rows in [('train.jsonl', train), ('metrics.jsonl', metrics)]:
            if (output/name).exists():
                rows.extend(r for r in map(json.loads, (output/name).read_text().splitlines()) if r['step'] <= state['step'])
        assert [r['step'] for r in train] == list(range(1, state['step']+1)), 'Committed training log incomplete'
        print('Resuming from update', state['step'], flush=True)
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
    epoch_steps = {data.updates_per_epoch*i for i in range(1, cfg.epochs+1)}

    def commit():
        start = time.perf_counter()
        baseline_jsonl(output/'train.jsonl', train); baseline_jsonl(output/'metrics.jsonl', metrics)
        save_checkpoint(state, latest, fingerprint)
        # Logs are persisted first. Latest commits the cursor; discard ahead rows on resume.
        sync_file(latest, output/'latest.pt')
        state['io_seconds'] += time.perf_counter()-start

    def evaluate_point():
        row = evaluate(state, pilot_cfg, data, device)
        row.update(epoch=state['step']/data.updates_per_epoch, consumed_tokens=state['consumed_tokens'])
        if state['step'] == 0 or state['step'] in epoch_steps or state['step'] == steps:
            start = time.perf_counter()
            row['blimp'], items = baseline_monitor(state, assets, cfg, device)
            name = f'step_{state["step"]:06d}_monitor.jsonl'
            baseline_jsonl(work/name, items); sync_file(work/name, output/name)
            row['monitor_file'] = name; row['monitor_sha256'] = digest_file(output/name)
            row['monitor_macro_accuracy'] = float(np.mean([x['accuracy'] for x in row['blimp']]))
            state['eval_seconds'] += time.perf_counter()-start
        row['confirmation_evaluated'] = False
        if state['step'] in epoch_steps or state['step'] == steps:
            name = f'step_{state["step"]:06d}_model.pt'
            start = time.perf_counter()
            torch.save({'model': state['model'].state_dict(), 'model_config': state['model_config'],
                'fingerprint': fingerprint, 'step': state['step'], 'scheme': 'sp_adamw'}, work/name)
            sync_file(work/name, output/name)
            row['model_file'] = name; row['model_sha256'] = digest_file(output/name)
            state['io_seconds'] += time.perf_counter()-start
        metrics.append(row)
        print('Evaluation', row['step'], 'epoch', round(row['epoch'], 2),
              'dev NLL', round(row['nll_balanced'], 4),
              'monitor', row.get('monitor_macro_accuracy'), flush=True)

    try:
        if state['step'] == 0 and not metrics:
            checks['sentence_scoring'] = check_scorers(state['model'], assets.tokenizer,
                assets.bos, assets.pad, assets.context, device)
            baseline_json(checks_path, checks)
            evaluate_point(); commit()
        while state['step'] < steps:
            train.append(update_once(state, pilot_cfg, data, device))
            step = state['step']
            if step % 20 == 0 or step == steps:
                print('Update', step, '/', steps, 'train NLL', round(train[-1]['train_nll'], 4), flush=True)
            if step % cfg.eval_every == 0 or step in epoch_steps or step == steps:
                evaluate_point()
            if step % cfg.checkpoint_every == 0 or step in epoch_steps or step == steps:
                commit()
        assert len(train) == steps and state['consumed_tokens'] == steps*4096
        measured = [r for r in train if r['step'] > max(20, cfg.warmup_updates)] or train
        result = {'status': 'PASS', 'phase': 'sp_three_epoch_learning_check', 'scheme': 'sp_adamw',
            'run_name': run_name, 'fingerprint': fingerprint, 'parameters': sum(p.numel() for p in state['model'].parameters()),
            'initial_state_sha256': initial_hash, 'updates': state['step'], 'tokens': state['consumed_tokens'],
            'completed_epochs': state['step']/data.updates_per_epoch,
            'initial_dev_nll': metrics[0]['nll_balanced'], 'final_dev_nll': metrics[-1]['nll_balanced'],
            'final_monitor': metrics[-1]['blimp'], 'final_monitor_macro_accuracy': metrics[-1]['monitor_macro_accuracy'],
            'validation_nll_decreased': metrics[-1]['nll_balanced'] < metrics[0]['nll_balanced'],
            'train_seconds': state['train_seconds'], 'eval_seconds': state['eval_seconds'], 'io_seconds': state['io_seconds'],
            'tokens_per_second': sum(r['target_tokens'] for r in measured)/sum(r['train_seconds'] for r in measured),
            'clipping_fraction': sum(r['clipped'] for r in train)/len(train),
            'peak_gpu_gib': torch.cuda.max_memory_allocated(device)/2**30 if device.type == 'cuda' else None,
            'verification_only': cfg.verification_only, 'full_part1_complete': False, 'confirmation_evaluated': False}
        baseline_json(output/'summary.json', result)
        print('Complete:', output, flush=True)
        return result
    except Exception as error:
        baseline_json(output/'failure.json', {'step': state['step'], 'type': type(error).__name__, 'message': str(error)})
        raise
    finally:
        del state; gc.collect()
        if device.type == 'cuda': torch.cuda.empty_cache()


def plot_gpt2_sp_baseline(output):
    import matplotlib.pyplot as plt
    output = Path(output)
    metrics = list(map(json.loads, (output/'metrics.jsonl').read_text().splitlines()))
    train = list(map(json.loads, (output/'train.jsonl').read_text().splitlines()))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for key, label in [('nll_balanced', 'Balanced dev'), ('nll_A', 'Dev A'), ('nll_B', 'Dev B')]:
        axes[0, 0].plot([r['epoch'] for r in metrics], [r[key] for r in metrics], marker='o', label=label)
    window = min(50, len(train))
    axes[0, 1].plot([r['epoch'] for r in train][window-1:],
        np.convolve([r['train_nll'] for r in train], np.ones(window)/window, mode='valid'), label=f'Train NLL ({window}-update mean)')
    grammar = [r for r in metrics if 'blimp' in r]
    for uid in BLIMP_EVAL_IDS:
        axes[1, 0].plot([r['epoch'] for r in grammar],
            [next(x['accuracy'] for x in r['blimp'] if x['UID'] == uid) for r in grammar], marker='o', label=uid)
    axes[1, 0].axhline(.5, color='gray', ls='--'); axes[1, 0].set_ylim(0, 1)
    axes[1, 1].plot([r['epoch'] for r in train], [r['gradient_norm_before_clip'] for r in train], alpha=.6, label='Gradient norm before clipping')
    axes[1, 1].axhline(1., color='red', ls='--', label='Clip threshold')
    for ax, title, ylabel in zip(axes.flat, ['Dev prediction loss', 'Training loss', 'BLiMP monitor only', 'Gradient norm'], ['NLL', 'NLL', 'Accuracy', 'L2 norm']):
        ax.set(xlabel='Epoch', ylabel=ylabel, title=title); ax.grid(alpha=.2); ax.legend(fontsize=7)
    fig.suptitle('Random-init GPT-2 project / SP + AdamW / Mix')
    fig.tight_layout(); fig.savefig(output/'learning_curves.png', dpi=160)
    plt.show()
    return fig
