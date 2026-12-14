"""Prepare BabyLM training data from two user-downloaded archives."""

import argparse
import json
import random
import tempfile
from dataclasses import replace
from pathlib import Path

from common import CONFIG, ROOT

from corpora import load_blimp, stage_babylm
from data import (
    BLIMP_IDS,
    FullStrictSmallConfig,
    build_assets,
    canonical_text,
    file_sha256,
    fss_json,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--babylm", type=Path, default=Path("data/raw/babylm_data.zip"))
    ap.add_argument("--blimp", type=Path, default=Path("data/raw/blimp.zip"))
    ap.add_argument("--output", type=Path, default=Path("data/processed"))
    ap.add_argument(
        "--tiny", action="store_true", help="For the small generated test corpus only"
    )
    args = ap.parse_args()
    cfg = FullStrictSmallConfig(**CONFIG["data"])
    if args.tiny:
        cfg = replace(
            cfg,
            vocab_size=320,
            context_length=128,
            sequences_per_update=4,
            validation_tokens_per_pool=512,
            observations_per_pool=8,
        )
    tasks = load_blimp(args.blimp, monitor_only=True)
    splits, monitor, phrases = {}, {}, []
    for uid in BLIMP_IDS:
        rows = tasks[uid]
        phrases.extend(
            canonical_text(row[k])
            for row in rows
            for k in ("sentence_good", "sentence_bad")
        )
        order = list(range(len(rows)))
        random.Random(cfg.eval_seed).shuffle(order)
        ids = [str(rows[i]["pairID"]) for i in order]
        splits[uid] = dict(
            UID=uid, seed=cfg.eval_seed, monitor=ids[:200], confirmation=ids[200:]
        )
        monitor[uid] = [rows[i] for i in order[:200]]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stage_babylm(args.babylm, root)
        inputs = {
            p.relative_to(root).as_posix(): file_sha256(p)
            for p in sorted(root.glob("*/*"))
        }
        fss_json(out / "blimp_splits.json", splits)
        fss_json(out / "monitor.json", monitor)
        report = build_assets(root, out, cfg, phrases, inputs)
    print(
        "Prepared",
        report["train_target_tokens_total"],
        "targets per epoch,",
        report["updates_per_epoch"],
        "updates per epoch.",
    )
    if not args.tiny:
        ref = json.loads((ROOT / "environment/original_assets.json").read_text())
        for k in ("tokenizer_sha256", "train_target_tokens_total", "updates_per_epoch"):
            print(
                k,
                "matches original"
                if report[k] == ref[k]
                else f"differs from original {ref[k]} (review inputs)",
            )


if __name__ == "__main__":
    main()
