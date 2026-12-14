"""Random-init GPT-2 project migration pilot, separate from old four-layer runs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import tarfile
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

if 'GPT2ProjectLM' not in globals():
    from gpt2_project import (GPT2ProjectConfig,GPT2ProjectLM,build_gpt2_sp_model,
        gpt2_token_loss_sum,gpt2_adamw_groups,audit_gpt2_architecture,gpt2_dependency_provenance)


@dataclass(frozen=True)
class GPT2PilotConfig:
    width: int = 768
    layers: int = 12
    position_capacity: int = 1024
    healthcheck_sequences: int = 4
    head_dim: int = 64
    init_seed: int = 11
    runtime_seed: int = 404
    order: str = 'mix'
    steps: int = 128
    micro_batch_size: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_updates: int = 10
    minimum_lr_ratio: float = 0.1
    clip_norm: float = 1.0
    precision: str = 'auto'
    device: str = 'cuda'
    eval_every: int = 64
    checkpoint_every: int = 64
    eval_blocks_per_pool: int | None = None


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024*1024):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')


def sync_file(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name+'.partial')
    shutil.copyfile(source, temporary)
    if digest_file(source) != digest_file(temporary):
        raise RuntimeError('Persistent copy checksum mismatch')
    temporary.replace(destination)


def load_frozen_assets(project_root, asset_id, local_root):
    persistent = Path(project_root)/'data/processed/lm_assets_v1'/asset_id
    outer = json.loads((persistent/'asset_report.json').read_text(encoding='utf-8'))
    assert outer['status'] == 'PASS' and outer['asset_id'] == asset_id
    local_root = Path(local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    bundle = local_root/'assets.tar.gz'
    if not bundle.exists():
        shutil.copyfile(persistent/'assets.tar.gz', bundle)
    assert digest_file(bundle) == outer['bundle_sha256'], 'Local bundle hash mismatch'
    with tarfile.open(bundle, 'r:gz') as archive:
        for member in archive.getmembers():
            target = local_root/member.name
            target.resolve().relative_to(local_root.resolve())
            if not member.isfile():
                raise RuntimeError('Only regular files are accepted in the asset bundle')
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
    root = local_root/'assets'
    for relative, expected in json.loads((root/'file_hashes.json').read_text()).items():
        target = root/relative
        target.resolve().relative_to(root.resolve())
        assert digest_file(target) == expected, relative
    return root, outer


class FrozenData:
    def __init__(self, root):
        root = Path(root)
        self.report = json.loads((root/'asset_report.json').read_text(encoding='utf-8'))
        self.cfg = self.report['config']
        self.context = self.cfg['context_length']
        self.global_batch = self.cfg['sequences_per_update']
        self.bos = self.report['special_token_ids']['<|bos|>']
        self.train, self.validation = {}, {}
        for section, destination in [('train',self.train), ('validation',self.validation)]:
            for pool in ['A','B']:
                values = np.load(root/f'{section}_{pool}.npy', allow_pickle=False)
                assert values.ndim == 1 and values.min() >= 3 and values.max() < self.cfg['vocab_size']
                stream = np.concatenate([np.array([self.bos],dtype=values.dtype),values])
                destination[pool] = (stream[:-1].reshape(-1,self.context),
                                     stream[1:].reshape(-1,self.context))
        self.per_pool = len(self.train['A'][0])//self.global_batch
        with np.load(root/'schedules.npz',allow_pickle=False) as schedule:
            self.orders = {key:schedule[key].copy() for key in schedule.files}
        self.updates_per_epoch = 2*self.per_pool
        for order in self.orders.values():
            for epoch in order:
                assert np.array_equal(np.sort(epoch),np.arange(self.updates_per_epoch))

    def train_batch(self, step, order):
        epoch, cursor = divmod(step,self.updates_per_epoch)
        batch_id = int(self.orders[order][epoch,cursor])
        pool = 'A' if batch_id < self.per_pool else 'B'
        start = (batch_id % self.per_pool)*self.global_batch
        x,y = self.train[pool]
        return (torch.from_numpy(x[start:start+self.global_batch].astype(np.int64)),
                torch.from_numpy(y[start:start+self.global_batch].astype(np.int64)),batch_id,pool)


def resolve_precision(cfg, device):
    if device.type == 'cpu':
        if cfg.precision not in ['auto','fp32']:
            raise ValueError('CPU diagnostic uses fp32')
        return 'fp32'
    if cfg.precision == 'auto':
        return 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
    if cfg.precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 not supported by this runtime')
    if cfg.precision not in ['fp32','bf16','fp16']:
        raise ValueError('Unknown precision')
    return cfg.precision


def amp_context(device, precision):
    if precision == 'fp32':
        return nullcontext()
    return torch.autocast(device_type=device.type,
                          dtype=torch.bfloat16 if precision == 'bf16' else torch.float16)


def lr_multiplier(step, cfg):
    if step < cfg.warmup_updates:
        return (step+1)/max(1,cfg.warmup_updates)
    fraction = min(1.0,(step-cfg.warmup_updates)/max(1,cfg.steps-cfg.warmup_updates))
    return cfg.minimum_lr_ratio+(1-cfg.minimum_lr_ratio)*0.5*(1+math.cos(math.pi*fraction))


def new_state(cfg, data, device, precision):
    ids=data.report['special_token_ids']
    model_cfg = GPT2ProjectConfig(vocab_size=data.cfg['vocab_size'],context_length=data.context,
        n_layers=cfg.layers,d_model=cfg.width,head_dim=cfg.head_dim,position_capacity=cfg.position_capacity,
        bos_token_id=ids['<|bos|>'],eos_token_id=ids['<|eos|>'],pad_token_id=ids['<|pad|>'])
    model=build_gpt2_sp_model(model_cfg,cfg.init_seed,device)
    groups=gpt2_adamw_groups(model,cfg.weight_decay)
    optimizer=torch.optim.AdamW(groups,lr=cfg.learning_rate,betas=(.9,.95),eps=1e-8,foreach=False)
    architecture=audit_gpt2_architecture(model,optimizer,cfg.weight_decay)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:lr_multiplier(step,cfg))
    scaler=torch.amp.GradScaler('cuda',enabled=precision=='fp16',init_scale=1024)
    random.seed(cfg.runtime_seed);np.random.seed(cfg.runtime_seed);torch.manual_seed(cfg.runtime_seed)
    return {'model':model,'optimizer':optimizer,'scheduler':scheduler,'scaler':scaler,
            'step':0,'consumed_tokens':0,'train_seconds':0.0,'eval_seconds':0.0,'io_seconds':0.0,
            'precision':precision,'model_config':asdict(model_cfg),'architecture_audit':architecture}


def rng_state():
    name,keys,pos,has_gauss,cached = np.random.get_state()
    return {'python':random.getstate(),'torch_cpu':torch.get_rng_state(),
            'torch_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'numpy':{'name':name,'keys':torch.from_numpy(keys.astype(np.int64)),
                     'pos':pos,'has_gauss':has_gauss,'cached':cached}}


def restore_rng(saved):
    random.setstate(saved['python']); torch.set_rng_state(saved['torch_cpu'])
    n = saved['numpy']
    np.random.set_state((n['name'],n['keys'].numpy().astype(np.uint32),n['pos'],n['has_gauss'],n['cached']))
    if saved['torch_cuda']:
        torch.cuda.set_rng_state_all(saved['torch_cuda'])


def save_checkpoint(state,path,fingerprint):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    payload = {key:state[key] for key in ['step','consumed_tokens','train_seconds','eval_seconds',
                                         'io_seconds','precision','model_config']}
    payload.update({'model':state['model'].state_dict(),'optimizer':state['optimizer'].state_dict(),
                    'scheduler':state['scheduler'].state_dict(),'scaler':state['scaler'].state_dict(),
                    'rng':rng_state(),'fingerprint':fingerprint})
    temporary = path.with_name(path.name+'.tmp')
    torch.save(payload,temporary); temporary.replace(path)


def restore_checkpoint(state,path,fingerprint):
    # Only load checkpoints generated by this pilot and matching its run fingerprint.
    saved = torch.load(path,map_location='cpu',weights_only=True)
    if saved['fingerprint'] != fingerprint:
        raise RuntimeError('Checkpoint config/code/assets/hardware mismatch; use a new run name.')
    if saved['precision'] != state['precision']:
        raise RuntimeError('Precision changed')
    for key in ['model','optimizer','scheduler','scaler']:
        state[key].load_state_dict(saved[key])
    for key in ['step','consumed_tokens','train_seconds','eval_seconds','io_seconds']:
        state[key] = saved[key]
    restore_rng(saved['rng'])


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def update_once(state,cfg,data,device):
    model,opt,scaler = state['model'],state['optimizer'],state['scaler']
    inputs,targets,batch_id,pool = data.train_batch(state['step'],cfg.order)
    model.train(); opt.zero_grad(set_to_none=True)
    n_targets = targets.numel()
    synchronize(device); start = time.perf_counter()
    loss_total = 0.0
    for offset in range(0,len(inputs),cfg.micro_batch_size):
        x = inputs[offset:offset+cfg.micro_batch_size].to(device)
        y = targets[offset:offset+cfg.micro_batch_size].to(device)
        with sdpa_kernel(SDPBackend.MATH),amp_context(device,state['precision']):
            loss_sum,_ = gpt2_token_loss_sum(model(x),y)
            loss = loss_sum/n_targets
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss; pilot stopped')
        scaler.scale(loss).backward()
        loss_total += float(loss_sum.detach())
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.clip_norm,error_if_nonfinite=True)
    used_lr = float(opt.param_groups[0]['lr'])
    old_scale = scaler.get_scale()
    scaler.step(opt); scaler.update()
    if scaler.get_scale() < old_scale:
        raise RuntimeError('AMP skipped an optimizer update; fix precision/config before continuing')
    state['scheduler'].step()
    synchronize(device); elapsed = time.perf_counter()-start
    state['step'] += 1; state['consumed_tokens'] += n_targets; state['train_seconds'] += elapsed
    return {'step':state['step'],'epoch':state['step']/data.updates_per_epoch,
            'batch_id':batch_id,'pool':pool,'train_nll':loss_total/n_targets,
            'learning_rate':used_lr,'gradient_norm_before_clip':float(norm),
            'clipped':bool(norm>cfg.clip_norm),'train_seconds':elapsed,
            'target_tokens':n_targets,'consumed_tokens':state['consumed_tokens']}


@torch.no_grad()
def evaluate(state,cfg,data,device):
    model = state['model']; was_training = model.training; model.eval()
    synchronize(device); start = time.perf_counter(); result = {'step':state['step']}
    try:
        for pool in ['A','B']:
            x,y = data.validation[pool]
            count_blocks = len(x) if cfg.eval_blocks_per_pool is None else min(len(x),cfg.eval_blocks_per_pool)
            total,count = 0.0,0
            for offset in range(0,count_blocks,cfg.micro_batch_size):
                inputs = torch.from_numpy(x[offset:min(offset+cfg.micro_batch_size,count_blocks)].astype(np.int64)).to(device)
                targets = torch.from_numpy(y[offset:min(offset+cfg.micro_batch_size,count_blocks)].astype(np.int64)).to(device)
                with sdpa_kernel(SDPBackend.MATH),amp_context(device,state['precision']):
                    value,n = gpt2_token_loss_sum(model(inputs),targets)
                total += float(value); count += n
            result[f'nll_{pool}'] = total/count; result[f'tokens_{pool}'] = count
    finally:
        model.train(was_training)
    result['nll_balanced'] = (result['nll_A']+result['nll_B'])/2
    assert math.isfinite(result['nll_balanced'])
    synchronize(device); result['eval_seconds'] = time.perf_counter()-start
    state['eval_seconds'] += result['eval_seconds']
    return result


def check_accumulation(cfg,data,device,precision):
    state = new_state(cfg,data,device,precision); model = state['model']
    x,y,_,_ = data.train_batch(0,cfg.order)
    # A four-sequence FP32 probe avoids a full-32 activation peak on the large model.
    # Production updates still consume all 32 sequences with normalized accumulation.
    x=x[:cfg.healthcheck_sequences].to(device);y=y[:cfg.healthcheck_sequences].to(device)
    model.zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH):
        total,_ = gpt2_token_loss_sum(model(x),y); (total/y.numel()).backward()
    expected = {name:p.grad.detach().cpu().clone() for name,p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    for offset in range(0,len(x),cfg.micro_batch_size):
        with sdpa_kernel(SDPBackend.MATH):
            total,_ = gpt2_token_loss_sum(model(x[offset:offset+cfg.micro_batch_size]),y[offset:offset+cfg.micro_batch_size])
            (total/y.numel()).backward()
    error_sq,reference_sq = 0.0,0.0
    for name,p in model.named_parameters():
        reference = expected[name].double(); actual = p.grad.detach().cpu().double()
        error_sq += float((actual-reference).square().sum()); reference_sq += float(reference.square().sum())
    relative_error = math.sqrt(error_sq/max(reference_sq,1e-30))
    if relative_error >= 5e-4:
        raise RuntimeError(f'FP32 accumulation gradient discrepancy: {relative_error}')
    return {'status':'PASS','fp32_gradient_relative_l2_error':relative_error,
            'probe_sequences':len(x),'probe_microbatch':cfg.micro_batch_size,
            'training_sequences_per_update':data.global_batch}


def check_resume(cfg,data,device,precision,local_run,fingerprint):
    first = new_state(cfg,data,device,precision)
    for _ in range(2): update_once(first,cfg,data,device)
    # Advance every RNG in this health check so restoration is actually challenged.
    random.random(); np.random.random(); torch.rand(3)
    if device.type=='cuda': torch.rand(3,device=device)
    path = Path(local_run)/'health_resume.pt'
    save_checkpoint(first,path,fingerprint)
    for _ in range(2): update_once(first,cfg,data,device)
    expected = {k:v.detach().cpu().clone() for k,v in first['model'].state_dict().items()}
    expected_lr = first['scheduler'].get_last_lr()
    expected_scaler = first['scaler'].state_dict()
    expected_random = [random.random(),float(np.random.random()),float(torch.rand(()))]
    if device.type=='cuda': expected_random.append(float(torch.rand((),device=device)))
    del first; gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    resumed = new_state(cfg,data,device,precision)
    restore_checkpoint(resumed,path,fingerprint)
    for _ in range(2): update_once(resumed,cfg,data,device)
    max_error = max(float((v-resumed['model'].state_dict()[k].detach().cpu()).abs().max())
                    for k,v in expected.items())
    assert max_error <= 1e-6, f'Resume parameter mismatch: {max_error}'
    assert resumed['step']==4 and resumed['consumed_tokens']==4*data.global_batch*data.context
    assert resumed['scheduler'].get_last_lr()==expected_lr
    assert resumed['scaler'].state_dict()==expected_scaler
    actual_random = [random.random(),float(np.random.random()),float(torch.rand(()))]
    if device.type=='cuda': actual_random.append(float(torch.rand((),device=device)))
    assert actual_random==expected_random, 'RNG restoration mismatch'
    return {'status':'PASS','steps':4,'split_at_step':2,'max_parameter_error':max_error,
            'optimizer_scheduler_scaler_and_cursor_restored':True,'rng_probe_matches':True}


def append_jsonl(path,value):
    with Path(path).open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(value)+'\n')


@torch.no_grad()
def check_gpt2_contract(cfg,data,device,precision):
    state=new_state(cfg,data,device,precision);model=state['model'];model.eval()
    x,y,_,_=data.train_batch(0,cfg.order);x=x[:1].to(device);y=y[:1].to(device)
    assert torch.equal(x[:,1:],y[:,:-1]),'Frozen targets are not shifted as expected'
    with sdpa_kernel(SDPBackend.MATH):
        logits=model(x)
        changed=x.clone();changed[:,-3:]=(changed[:,-3:]+1)%model.cfg.vocab_size
        other=model(changed)
        causal_error=float((logits[:,:-3]-other[:,:-3]).abs().max())
        hf=model.backbone(input_ids=x,labels=x,use_cache=False,return_dict=True)
        aligned,count=gpt2_token_loss_sum(logits[:,:-1],y[:,:-1])
        shift_error=abs(float(hf.loss)-float(aligned/count))
        uniform=torch.zeros_like(logits)
        total,n=gpt2_token_loss_sum(uniform,y)
    assert logits.shape==(1,data.context,model.cfg.vocab_size)
    assert causal_error<1e-5 and shift_error<1e-5,(causal_error,shift_error)
    assert abs(float(total/n)-math.log(model.cfg.vocab_size))<2e-5
    assert n==data.context
    return {'status':'PASS','causal_max_error':causal_error,
            'hf_internal_shift_vs_explicit_overlap_error':shift_error,
            'external_targets_include_final_token':True,'targets_per_sequence':n,
            'logits_shape':list(logits.shape),'parameters':sum(p.numel() for p in model.parameters())}


def run_gpt2_pilot(project_root,asset_root,local_work,run_name,cfg=None,code_hashes=None):
    cfg = cfg or GPT2PilotConfig()
    if not 1<=cfg.micro_batch_size<cfg.healthcheck_sequences<=32:
        raise ValueError('Choose microbatch smaller than FP32 health probe, at most32 sequences')
    if cfg.healthcheck_sequences%cfg.micro_batch_size:
        raise ValueError('Health probe must divide into equal microbatches')
    if cfg.micro_batch_size <= 0 or 32 % cfg.micro_batch_size:
        raise ValueError('micro_batch_size must divide 32; global batch stays 32')
    device = torch.device(cfg.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime, then run this notebook again')
    precision = resolve_precision(cfg,device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    data = FrozenData(asset_root)
    assert data.global_batch==32 and cfg.steps>=4
    assert cfg.steps <= data.orders[cfg.order].size
    hardware = {'device':device.type,'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                'torch':str(torch.__version__),'cuda_build':torch.version.cuda,'precision':precision,
                'attention_backend':'SDPBackend.MATH; deterministic algorithms enabled'}
    fingerprint = {'pilot_config':asdict(cfg),'asset_id':data.report['asset_id'],
                   'hardware':hardware,'code_hashes':code_hashes,
                   'model_family':'gpt2_project_v2','dependency':gpt2_dependency_provenance()}
    fingerprint['sha256'] = hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()
    persistent = Path(project_root)/'runs/gpt2_project_v2/pilot'/run_name
    local_run = Path(local_work)/run_name
    local_run.mkdir(parents=True,exist_ok=True); persistent.mkdir(parents=True,exist_ok=True)
    summary_path = persistent/'pilot_summary.json'
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding='utf-8'))
        assert previous['fingerprint']==fingerprint, 'Existing run has different settings; change RUN_NAME'
        assert previous['status']=='PASS'
        print('Existing completed pilot:',persistent)
        return previous
    metadata_path = persistent/'metadata.json'
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        assert previous['fingerprint']==fingerprint, 'Existing run has different settings; change RUN_NAME'
    dump_json(local_run/'metadata.json',{'phase':'gpt2_migration_pilot_not_formal','fingerprint':fingerprint})
    sync_file(local_run/'metadata.json',metadata_path)

    if (persistent/'checks.json').exists():
        checks = json.loads((persistent/'checks.json').read_text())
        assert checks['fingerprint_sha256']==fingerprint['sha256'] and checks['status']=='PASS'
    else:
        print('Checking GPT-2 architecture, causal logits and shifted-target interface...')
        contract=check_gpt2_contract(cfg,data,device,precision)
        gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
        print('Checking four-sequence FP32 reference vs accumulated gradients...')
        accumulation = check_accumulation(cfg,data,device,precision)
        gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
        print('Checking 4 updates vs 2 + save/restore + 2, using selected precision...')
        recovery = check_resume(cfg,data,device,precision,local_run,fingerprint)
        checks = {'status':'PASS','fingerprint_sha256':fingerprint['sha256'],
                  'model_contract':contract,'accumulation':accumulation,'resume':recovery}
        dump_json(local_run/'checks.json',checks)
        sync_file(local_run/'checks.json',persistent/'checks.json')
    print('Health checks PASS:',checks)
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device)
    state = new_state(cfg,data,device,precision)
    initial_hash = hashlib.sha256()
    for name,param in state['model'].state_dict().items():
        initial_hash.update(name.encode()); initial_hash.update(param.detach().cpu().numpy().tobytes())
    initial_state_sha256 = initial_hash.hexdigest()
    group_by_param = {id(p):index for index,g in enumerate(state['optimizer'].param_groups) for p in g['params']}
    group_audit = [{'name':name,'shape':list(p.shape),'group':group_by_param[id(p)],
                   'weight_decay':state['optimizer'].param_groups[group_by_param[id(p)]]['weight_decay'],
                   'initial_effective_lr':state['optimizer'].param_groups[group_by_param[id(p)]]['lr']}
                  for name,p in state['model'].named_parameters()]
    dump_json(local_run/'architecture_audit.json',state['architecture_audit'])
    sync_file(local_run/'architecture_audit.json',persistent/'architecture_audit.json')
    dump_json(local_run/'param_groups.json',group_audit)
    sync_file(local_run/'param_groups.json',persistent/'param_groups.json')
    dump_json(local_run/'metadata.json',{'phase':'gpt2_migration_pilot_not_formal','fingerprint':fingerprint,
              'initial_state_sha256':initial_state_sha256,
              'parameters':sum(p.numel() for p in state['model'].parameters()),
              'optimizer':{'betas':[0.9,0.95],'eps':1e-8,'foreach':False}})
    sync_file(local_run/'metadata.json',metadata_path)
    latest = local_run/'latest.pt'
    for name in ['train_log.jsonl','eval_log.jsonl']:
        if (persistent/name).exists():shutil.copyfile(persistent/name,local_run/name)
    if (persistent/'latest.pt').exists():
        shutil.copyfile(persistent/'latest.pt',latest)
        restore_checkpoint(state,latest,fingerprint)
        print('Resumed at next batch cursor:',state['step'])
    else:
        initial = evaluate(state,cfg,data,device)
        append_jsonl(local_run/'eval_log.jsonl',initial)
        save_checkpoint(state,latest,fingerprint)
        sync_file(latest,persistent/'latest.pt')
        sync_file(local_run/'eval_log.jsonl',persistent/'eval_log.jsonl')
        print('Initial validation:',initial)
    try:
        while state['step'] < cfg.steps:
            row = update_once(state,cfg,data,device)
            append_jsonl(local_run/'train_log.jsonl',row)
            if state['step']%20==0 or state['step']==cfg.steps:
                print('step',row['step'],'train NLL',round(row['train_nll'],4),
                      'tokens/s',round(row['target_tokens']/row['train_seconds']),
                      'LR',round(row['learning_rate'],7))
            if state['step']%cfg.eval_every==0 or state['step']==cfg.steps:
                validation = evaluate(state,cfg,data,device)
                append_jsonl(local_run/'eval_log.jsonl',validation)
                print('Validation:',validation)
            if state['step']%cfg.checkpoint_every==0 or state['step']==cfg.steps:
                start=time.perf_counter()
                save_checkpoint(state,latest,fingerprint)
                sync_file(latest,persistent/'latest.pt')
                for name in ['train_log.jsonl','eval_log.jsonl']:
                    if (local_run/name).exists():sync_file(local_run/name,persistent/name)
                state['io_seconds'] += time.perf_counter()-start
    except Exception as error:
        dump_json(local_run/'failure.json',{'status':'FAILED','step':state['step'],
                  'error_type':type(error).__name__,'message':str(error),'fingerprint':fingerprint})
        sync_file(local_run/'failure.json',persistent/'failure.json')
        raise
    train_rows=[json.loads(line) for line in (local_run/'train_log.jsonl').read_text().splitlines()]
    eval_rows=[json.loads(line) for line in (local_run/'eval_log.jsonl').read_text().splitlines()]
    # A resume may replay unsynced log rows: latest checkpoint cursor is authoritative.
    train_by_step={r['step']:r for r in train_rows if r['step']<=cfg.steps}
    eval_by_step={r['step']:r for r in eval_rows if r['step']<=cfg.steps}
    measured=[r for step,r in sorted(train_by_step.items()) if step>max(20,cfg.warmup_updates)]
    speed=sum(r['target_tokens'] for r in measured)/sum(r['train_seconds'] for r in measured) if measured else None
    first,last=eval_by_step[min(eval_by_step)],eval_by_step[max(eval_by_step)]
    summary={'status':'PASS','phase':'gpt2_migration_pilot_not_formal','scheme':'sp_adamw',
             'model_family':'gpt2_project_v2','parameters':sum(p.numel() for p in state['model'].parameters()),
             'fingerprint':fingerprint,'checks':checks,
             'initial_state_sha256':initial_state_sha256,
             'successful_updates':state['step'],'consumed_tokens':state['consumed_tokens'],
             'initial_validation':first,'final_validation':last,
             'validation_nll_decreased':last['nll_balanced']<first['nll_balanced'],
             'steady_train_tokens_per_second':speed,'train_seconds':state['train_seconds'],
             'eval_seconds':state['eval_seconds'],'checkpoint_sync_seconds':state['io_seconds'],
             'peak_gpu_memory_gib':torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else None,
             'clipping_fraction':sum(r['clipped'] for r in train_by_step.values())/len(train_by_step),
             'not_completed':['formal_3_epoch_runs','BLiMP_and_KL_by_separate_evaluator','GPT2_specific_mup','GPT2_specific_Muon','fair_LR_search'],
             'timing_scope':'Synchronized update times, math attention backend; warmup excluded for steady speed.'}
    dump_json(local_run/'pilot_summary.json',summary)
    sync_file(local_run/'pilot_summary.json',summary_path)
    print('PASS: GPT-2 SP migration pilot completed. Formal Part I/II not run.')
    print(json.dumps(summary,indent=2))
    print('Persistent run:',persistent)
    return summary
