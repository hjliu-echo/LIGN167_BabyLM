"""Train one GPT-2 model from scratch and save checkpoints for BLiMP."""

import argparse
import copy
import json
import os
import platform
from pathlib import Path
from types import SimpleNamespace

from common import CONFIG, ROOT

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from tokenizers import Tokenizer

from data import file_sha256, fss_json
from scoring import score_monitor
from training import TrainingData, new_state, update, validation


def train_probe(data):
    indices = json.loads((ROOT / "configs/train_probe_indices.json").read_text())
    probe = copy.copy(data)
    probe.validation = {}
    for pool, ids in indices.items():
        x, y = (a.reshape(-1, data.context) for a in data.train[pool])
        if max(ids) >= len(x) or (y[ids] == -100).any():
            ids = np.where((y != -100).all(axis=1))[0][:512]
        if not len(ids):
            return None
        probe.validation[pool] = (x[ids], y[ids])
    return probe


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", type=Path, default=Path("data/processed"))
    ap.add_argument("--output", type=Path)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--scheme", choices=CONFIG["schemes"], default="sp_adamw")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--backend", choices=["flash", "math"])
    ap.add_argument(
        "--max-updates", type=int, help="Stop early without shortening the LR schedule"
    )
    ap.add_argument("--micro-batch-size", type=int)
    ap.add_argument(
        "--tiny",
        action="store_true",
        help="Small CPU-compatible test model, not a reported run",
    )
    args = ap.parse_args()
    if args.device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        ap.error(
            "Training defaults to a BF16 CUDA GPU. For the CPU test use --device cpu --tiny."
        )
    if args.device == "cpu" and args.backend == "flash":
        ap.error("Flash attention requires CUDA")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    data = TrainingData(args.assets)
    opts = CONFIG["schemes"][args.scheme]
    cfg = SimpleNamespace(
        **CONFIG["training"],
        scheme=args.scheme,
        init_seed=args.seed,
        device=args.device,
        precision="fp32" if args.device == "cpu" else "bf16",
        learning_rate=opts["learning_rate"],
        muon_lr=opts["muon_lr"],
    )
    if args.tiny:
        cfg.width, cfg.layers, cfg.base_width, cfg.micro_batch_size = 128, 1, 64, 2
    elif data.cfg != CONFIG["data"]:
        ap.error(
            "Prepare the standard assets for a full run or pass --tiny for the test fixture."
        )
    if args.micro_batch_size is not None:
        cfg.micro_batch_size = args.micro_batch_size
    if cfg.micro_batch_size < 1:
        ap.error("Microbatch size must be positive.")
    policy = dict(
        micro_batch_size=cfg.micro_batch_size,
        attention_backend=args.backend
        or ("flash" if args.device == "cuda" else "math"),
        fused_adamw=args.device == "cuda" and opts["fused_adamw"],
    )
    horizon = data.updates_per_epoch * cfg.epochs
    stop = horizon if args.max_updates is None else args.max_updates
    if not 1 <= stop <= horizon:
        ap.error(f"Choose 1 to {horizon} updates.")
    out = args.output or Path("runs") / f"seed{args.seed}" / args.scheme
    if out.exists() and any(out.iterdir()):
        ap.error("Use a fresh --output directory to keep previous checkpoints.")
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.assets / "tokenizer.json"))
    monitor = json.loads((args.assets / "monitor.json").read_text(encoding="utf-8"))
    probe = train_probe(data)
    state = new_state(cfg, data, policy, horizon)
    manifest = dict(
        config=vars(cfg),
        policy=policy,
        torch=str(torch.__version__),
        python=platform.python_version(),
        device_name=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        tiny=args.tiny,
        horizon=horizon,
        peak_lrs=state["peak_lrs"],
        weight_decays=state["group_weight_decays"],
        parameters=sum(p.numel() for p in state["model"].parameters()),
        tokenizer_sha256=file_sha256(args.assets / "tokenizer.json"),
        asset_id=data.report["asset_id"],
    )
    fss_json(out / "run_config.json", manifest)
    per_epoch = data.updates_per_epoch
    dev_steps = {0, stop, *range(per_epoch, stop + 1, per_epoch)}
    if horizon == 9080:
        dev_steps.update(CONFIG["dev_steps"])
    loss_sum = 0.0
    tokens = 0

    def validate():
        step = state["step"]
        row = validation(state, cfg, data, policy)
        row["train_seconds"] = state["train_seconds"]
        if step % per_epoch == 0:
            if probe is not None:
                row["fixed_train_nll"] = validation(state, cfg, probe, policy)[
                    "nll_balanced"
                ]
            decisions = score_monitor(
                state["model"],
                tokenizer,
                monitor,
                torch.device(cfg.device),
                cfg.precision,
                32 if args.tiny else 8,
            )
            fss_json(out / f"monitor_{step}.json", decisions)
            row["monitor_accuracy"] = float(
                np.mean([v for task in decisions.values() for v in task.values()])
            )
            if tokens:
                row["online_train_nll"] = loss_sum / tokens
        with (out / "validation.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
        print(f"Step {step}/{horizon}  dev NLL {row['nll_balanced']:.5f}", flush=True)

    validate()
    with (out / "training.jsonl").open("w") as log:
        for step in range(1, stop + 1):
            row = update(state, cfg, data, policy)
            print(json.dumps(row), file=log)
            loss_sum += row["train_nll"] * row["target_tokens"]
            tokens += row["target_tokens"]
            if step in dev_steps:
                log.flush()
                validate()
            if step % per_epoch == 0:
                loss_sum, tokens = 0.0, 0
            if step == stop or (
                step % per_epoch == 0
                and step // per_epoch in CONFIG["full_blimp_epochs"]
            ):
                filename = (
                    f"epoch_{step // per_epoch}.pt"
                    if step % per_epoch == 0
                    else f"step_{step}.pt"
                )
                torch.save(
                    dict(
                        step=step,
                        epoch=step / per_epoch,
                        model_config=state["model_config"],
                        parametrization_spec=state["model"].parametrization_spec,
                        model=state["model"].state_dict(),
                        tokenizer_sha256=manifest["tokenizer_sha256"],
                        tiny=args.tiny,
                    ),
                    out / filename,
                )
    manifest.update(
        completed_updates=stop,
        consumed_tokens=state["consumed_tokens"],
        train_seconds=state["train_seconds"],
    )
    fss_json(out / "run_config.json", manifest)


if __name__ == "__main__":
    main()
