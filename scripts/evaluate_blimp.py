"""Score a checkpoint on 67 BLiMP tasks and the 63-task subset."""

import argparse
import csv
import json
from pathlib import Path

import common  # noqa: F401
import numpy as np
import torch
from tokenizers import Tokenizer

from corpora import load_blimp
from data import BLIMP_IDS, file_sha256, fss_json
from model import GPT2ProjectConfig
from optimizers import build_gpt2_scheme
from scoring import score_monitor, score_pairs


def save_table(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--assets", type=Path, default=Path("data/processed"))
    ap.add_argument(
        "--blimp", "--blimp-zip", type=Path, default=Path("data/raw/blimp.zip")
    )
    ap.add_argument("--output", type=Path)
    ap.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit-pairs", type=int, help="For smoke tests only, per task")
    args = ap.parse_args()
    if args.limit_pairs is not None and not 1 <= args.limit_pairs <= 1000:
        ap.error("Choose 1–1000 pairs per task.")
    if args.batch_size < 1:
        ap.error("Batch size must be positive.")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    precision = (
        "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = GPT2ProjectConfig(**ckpt["model_config"])
    spec = ckpt["parametrization_spec"]
    tokfile = args.assets / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokfile))
    if tokenizer.get_vocab_size() != cfg.vocab_size or ckpt.get(
        "tokenizer_sha256", file_sha256(tokfile)
    ) != file_sha256(tokfile):
        raise ValueError(
            "Provide the tokenizer used to train this checkpoint via --assets."
        )
    model = build_gpt2_scheme(
        cfg,
        spec["scheme"],
        spec["seed"],
        spec["base_width"],
        device,
        initialize_scaling=False,
    )
    model.load_state_dict(ckpt.pop("model"))
    model.eval()
    tasks = load_blimp(args.blimp)
    full = args.limit_pairs in (None, 1000)
    out = args.output or args.checkpoint.parent / (
        ("blimp_" if full else "smoke_") + args.checkpoint.stem
    )
    out.mkdir(exist_ok=True, parents=True)
    summary = dict(
        scheme=spec["scheme"],
        seed=spec["seed"],
        step=ckpt["step"],
        epoch=ckpt.get("epoch"),
        tiny=ckpt.get("tiny", False),
        precision=precision,
        batch_size=args.batch_size,
        full_dataset=full,
        checkpoint_sha256=file_sha256(args.checkpoint),
    )
    replay = args.checkpoint.parent / f"monitor_{ckpt['step']}.json"
    if replay.exists():
        prior = json.loads(replay.read_text())
        selected = {}
        for uid, decisions in prior.items():
            by_id = {str(row["pairID"]): row for row in tasks[uid]}
            selected[uid] = [by_id[i] for i in decisions]
        new = score_monitor(
            model, tokenizer, selected, device, precision, args.batch_size
        )
        summary["monitor_pair_agreement"] = float(
            np.mean(
                [new[u][i] == v for u, task in prior.items() for i, v in task.items()]
            )
        )
    records = []
    for uid, rows in tasks.items():
        rows = rows[: args.limit_pairs]
        margins, lengths = score_pairs(
            model, tokenizer, rows, device, precision, args.batch_size
        )
        raw = rows[0]["linguistics_term"]
        group = "argument_structure" if raw == "s-selection" else raw
        records.append(
            dict(
                UID=uid,
                phenomenon=group,
                pairs=len(rows),
                correct=int((margins > 0).sum()),
                ties=int((margins == 0).sum()),
                accuracy=float((margins > 0).mean()),
                mean_margin=float(margins.mean()),
                sentences_over_context=int((lengths > cfg.context_length).sum()),
            )
        )
        if len(records) % 5 == 0:
            print(f"{len(records)}/67", flush=True)

    def aggregate(rows):
        n = sum(r["pairs"] for r in rows)
        correct = sum(r["correct"] for r in rows)
        return dict(tasks=len(rows), pairs=n, correct=correct, accuracy=correct / n)

    groups = [
        dict(phenomenon=g, **aggregate([r for r in records if r["phenomenon"] == g]))
        for g in sorted({r["phenomenon"] for r in records})
    ]
    summary.update(
        n_tasks=len(records),
        n_pairs=aggregate(records)["pairs"],
        n_phenomena=len(groups),
    )
    if full:
        summary.update(
            full_67_accuracy=aggregate(records)["accuracy"],
            new_63_accuracy=aggregate(
                [r for r in records if r["UID"] not in BLIMP_IDS]
            )["accuracy"],
        )
    else:
        summary.update(sample_accuracy=aggregate(records)["accuracy"])
    save_table(out / "task_scores.csv", records)
    save_table(out / "phenomenon_scores.csv", groups)
    fss_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
