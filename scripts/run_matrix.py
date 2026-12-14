"""Run the 12 final fits, then generate fresh tables and figures in a separate directory."""

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

from common import CONFIG, ROOT


def run(script, *args):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *map(str, args)], check=True
    )


def write_table(dest, rows):
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", type=Path, default=Path("data/processed"))
    ap.add_argument("--blimp", type=Path, default=Path("data/raw/blimp.zip"))
    ap.add_argument("--root", type=Path, default=Path("runs/matrix"))
    ap.add_argument("--backend", choices=["math", "flash"], default="flash")
    ap.add_argument("--micro-batch-size", type=int, default=8)
    args = ap.parse_args()
    results = args.root / "results"
    results.mkdir(parents=True, exist_ok=True)
    scores, curves, timing = [], [], []
    for seed in CONFIG["seeds"]:
        for scheme in CONFIG["schemes"]:
            folder = args.root / f"seed{seed}" / scheme
            manifest = folder / "run_config.json"
            if not manifest.exists():
                run(
                    "train.py",
                    "--seed",
                    seed,
                    "--scheme",
                    scheme,
                    "--output",
                    folder,
                    "--assets",
                    args.assets,
                    "--backend",
                    args.backend,
                    "--micro-batch-size",
                    args.micro_batch_size,
                )
            info = json.loads(manifest.read_text())
            if info.get("completed_updates") != info["horizon"] or info["tiny"]:
                raise RuntimeError(
                    f"Incomplete or test run: {folder}. Move it aside and restart the matrix to retrain this arm."
                )
            trace = [
                json.loads(line)
                for line in (folder / "validation.jsonl").read_text().splitlines()
            ]
            epochs = {
                int(row["epoch"]): row
                for row in trace
                if row["epoch"] > 0 and row["epoch"].is_integer()
            }
            first = next((r for r in trace if r["nll_balanced"] <= 4.8), {})
            timing.append(
                dict(
                    seed=seed,
                    scheme=scheme,
                    step_at_nll_4_8=first.get("step"),
                    tokens_to_nll_4_8=first.get("consumed_tokens"),
                    train_minutes_to_nll_4_8=first["train_seconds"] / 60
                    if first
                    else None,
                    train_minutes=info["train_seconds"] / 60,
                    dev_perplexity_epoch5=math.exp(epochs[5]["nll_balanced"]),
                )
            )
            if seed == 33:
                for epoch, r in epochs.items():
                    curves.append(
                        dict(
                            scheme=scheme,
                            epoch=epoch,
                            step=r["step"],
                            online_train_nll=r["online_train_nll"],
                            fixed_train_nll=r["fixed_train_nll"],
                            dev_nll=r["nll_balanced"],
                            dev_train_gap=r["nll_balanced"] - r["fixed_train_nll"],
                            monitor_accuracy=r["monitor_accuracy"],
                        )
                    )
            for epoch in CONFIG["full_blimp_epochs"]:
                report = folder / f"blimp_epoch_{epoch}" / "summary.json"
                if not report.exists():
                    run(
                        "evaluate_blimp.py",
                        "--checkpoint",
                        folder / f"epoch_{epoch}.pt",
                        "--assets",
                        args.assets,
                        "--blimp",
                        args.blimp,
                    )
                metrics = json.loads(report.read_text())
                scores.append(
                    dict(
                        epoch=epoch,
                        scheme=scheme,
                        step=metrics["step"],
                        seed=seed,
                        dropout=info["config"]["dropout"],
                        weight_decay=info["config"]["weight_decay"],
                        dev_nll=epochs[epoch]["nll_balanced"],
                        full_67_accuracy=metrics["full_67_accuracy"],
                        new_63_accuracy=metrics["new_63_accuracy"],
                        monitor_pair_agreement=metrics.get("monitor_pair_agreement"),
                    )
                )
            write_table(results / "seed_blimp_by_epoch.csv", scores)
            write_table(results / "training_efficiency.csv", timing)
    write_table(results / "matrix_2x2_epochs_seed33.csv", curves)
    run("analyze_results.py", "--results", results)
    run("make_figures.py", "--results", results, "--output", args.root / "figures")


if __name__ == "__main__":
    main()
