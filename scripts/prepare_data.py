"""Validate the original frozen bundle or build assets using recovered source.

The official corpus archive and four monitored BLiMP splits must be provided
locally. No raw datasets are redistributed by this project.
"""
import argparse
import json
from pathlib import Path
from common import CONFIG

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("unpack", help="Verify and extract the original Task 17 bundle")
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p = sub.add_parser("build", help="Build assets using the recovered preprocessing implementation")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()
    from full_strict_small_assets import (FullStrictSmallConfig, extract_full_strict_small,
        prepare_full_strict_small, load_full_strict_small_assets)
    if args.command == "unpack":
        report = json.loads((args.bundle_dir / "asset_report.json").read_text())
        for key in ("asset_id", "bundle_sha256", "file_manifest_sha256", "tokenizer_sha256"):
            if report[key] != CONFIG["frozen_assets"][key]:
                raise ValueError(f"Frozen asset mismatch: {key}")
        root, _ = load_full_strict_small_assets(args.bundle_dir, args.work_dir)
        print(f"Verified original assets: {root}")
    else:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        corpus = extract_full_strict_small(args.project_root, args.work_dir / "corpus")
        cfg = FullStrictSmallConfig(vocab_size=16384, context_length=256,
                                    sequences_per_update=32, epochs=args.epochs)
        result = prepare_full_strict_small(args.project_root, corpus,
                                         args.work_dir / "build", cfg=cfg)
        print(json.dumps(result, indent=2))
        print("Rebuilt assets: verify their identity against the original recipe before comparing with published results.")

if __name__ == "__main__":
    main()
