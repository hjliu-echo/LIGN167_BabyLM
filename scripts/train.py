"""Convenience training entry point reconstructed from Task 33's recovered core.

This applies the final report's shared 2x2 configuration. It is not an exact
copy of the unavailable Task 40/41/46 drivers. New outputs are kept separate
from the archived result CSVs. Full GPU reruns have not been validated here.
"""
import argparse
import json
import os
from pathlib import Path
import copy
from common import CONFIG

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scheme", choices=CONFIG["schemes"], required=True)
    ap.add_argument("--seed", type=int, choices=CONFIG["seeds"], required=True)
    ap.add_argument("--assets", type=Path, required=True, help="Unpacked Task 17 assets folder")
    ap.add_argument("--output", type=Path, required=True, help="New, empty output folder")
    ap.add_argument("--backend", choices=["flash", "math"], default="flash")
    ap.add_argument("--fused-adamw", action="store_true", help="Enable fused AdamW for AdamW-only schemes")
    ap.add_argument("--train-probe-indices", type=Path, help="Optional original Task 29 train-probe JSON")
    ap.add_argument("--order", choices=["mix", "a_then_b", "b_then_a"], default="mix",
                    help="Non-mixed orders are new exploratory runs; not reported Part II replicas")
    ap.add_argument("--max-updates", type=int, help="Optional shorter smoke run, retaining the full LR horizon")
    args = ap.parse_args()
    if args.fused_adamw and args.scheme.endswith("muon"):
        ap.error("The mixed Muon/AdamW implementation does not support fused AdamW")
    if args.output.exists() and any(args.output.iterdir()):
        ap.error("Choose a new empty output folder")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    import numpy as np
    from dataclasses import asdict
    from full_strict_small_assets import verify_full_strict_small
    from full_strict_small_pilot import Full14Data, full14_configure_runtime, full14_validation
    from part1_pilot import Part1PilotConfig, new_state, update
    from gpt2_gpu_pilot import digest_file
    from gpt2_project import gpt2_expected_parameters
    from evaluate_gpt2_pilot import state_digest

    verify_full_strict_small(args.assets)
    data = Full14Data(args.assets)
    asset = CONFIG["frozen_assets"]
    if data.report["asset_id"] != asset["asset_id"]:
        raise ValueError("Expected original Task 17 frozen assets.")
    for name, key in [("tokenizer.json", "tokenizer_sha256"),
                      ("schedules.npz", "schedules_sha256"),
                      ("observations.npz", "observations_sha256"),
                      ("file_hashes.json", "file_manifest_sha256")]:
        if digest_file(args.assets / name) != asset[key]:
            raise ValueError(f"Frozen asset hash mismatch: {name}")
    tr = CONFIG["training"]
    scheme = CONFIG["schemes"][args.scheme]
    assert (data.context, data.global_batch, data.updates_per_epoch, data.tokens_per_epoch) == (256, 32, 1816, 14873734)
    cfg = Part1PilotConfig(
        scheme=args.scheme, init_seed=args.seed, order=args.order,
        width=768, layers=12, base_width=128, context_length=256,
        learning_rate=scheme["adam_lr"], muon_lr=scheme["muon_lr"] or 0.005,
        epochs=tr["epochs"], global_batch_size=tr["global_batch_size"],
        micro_batch_size=tr["micro_batch_size"], weight_decay=tr["weight_decay"],
        dropout=tr["dropout"], embedding_dropout=tr["embedding_dropout"],
        attention_dropout=tr["attention_dropout"], warmup_ratio=tr["warmup_ratio"],
        minimum_lr_ratio=tr["minimum_lr_ratio"], clip_norm=tr["clip_norm"],
        adam_betas=tuple(tr["adam_betas"]), adam_eps=tr["adam_eps"],
        runtime_seed=tr["runtime_seed"], precision=tr["precision"], device="cuda")
    full14_configure_runtime(cfg)
    horizon = cfg.epochs * data.updates_per_epoch
    maximum = args.max_updates if args.max_updates is not None else horizon
    if not 1 <= maximum <= horizon:
        ap.error("--max-updates must be between 1 and 9080")
    policy = {"micro_batch_size": cfg.micro_batch_size, "attention_backend": args.backend,
              "fused_adamw": args.fused_adamw}
    state = new_state(cfg, data, policy, horizon)
    initial_hash = state_digest(state["model"])
    assert sum(p.numel() for p in state["model"].parameters()) == CONFIG["model"]["parameters"]
    assert abs(state["scheduler"].base_lrs[0]) > 0
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "reconstructed_runner", "config": asdict(cfg), "policy": policy,
                "initial_state_sha256": initial_hash, "max_updates": maximum, "schedule_horizon": horizon,
                "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0)}
    (args.output / "run_config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    probe = None
    if args.train_probe_indices:
        indices = json.loads(args.train_probe_indices.read_text())
        if "train_probe_indices" in indices:
            indices = indices["train_probe_indices"]
        probe = copy.copy(data)
        probe.validation = {}
        for pool, ids in indices.items():
            x, y = (a[:-1].reshape(-1, data.context) for a in data.train[pool])
            probe.validation[pool] = (x[ids], y[ids])
            if not np.all(probe.validation[pool][1] != -100):
                raise ValueError("Padded train-probe targets")
    val_steps = {0, maximum} | {round(data.updates_per_epoch * (e + f / 5))
                                for e in range(cfg.epochs) for f in range(1, 6)}
    checkpoint_steps = {data.updates_per_epoch * e for e in CONFIG["evaluation"]["blimp_epochs"]}
    def validate():
        row = full14_validation(state, cfg, data, policy)
        record = {"step": state["step"], "epoch": state["step"] / data.updates_per_epoch,
                  "consumed_tokens": state["consumed_tokens"], "training_seconds": state["train_seconds"],
                  **row}
        if probe is not None:
            record["fixed_train_nll"] = full14_validation(state, cfg, probe, policy)["nll_balanced"]
            record["dev_train_gap"] = record["nll_balanced"] - record["fixed_train_nll"]
        with (args.output / "validation.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(record, flush=True)
    def checkpoint():
        step = state["step"]
        path = args.output / f"step_{step:06d}_model.pt"
        torch.save({"step": step, "model_config": state["model_config"],
              "parametrization_spec": state["model"].parametrization_spec,
              "model": state["model"].state_dict(),
              "initial_state_sha256": initial_hash}, path)
    validate()
    with (args.output / "training.jsonl").open("a") as log:
        for _ in range(maximum):
            row = update(state, cfg, data, policy)
            log.write(json.dumps(row) + "\n")
            step = state["step"]
            if step in val_steps:
                log.flush()
                validate()
            if step in checkpoint_steps:
                checkpoint()
    if maximum == horizon and state["consumed_tokens"] != tr["target_token_presentations"]:
        raise RuntimeError("Token exposure mismatch")
    manifest["completed_updates"] = state["step"]
    manifest["consumed_tokens"] = state["consumed_tokens"]
    (args.output / "run_config.json").write_text(json.dumps(manifest, indent=2) + "\n")

if __name__ == "__main__":
    main()
