"""CPU integration test on synthetic training data and real BLiMP pairs."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from fixture import create

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *map(str, args)], check=True
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blimp", type=Path, default=Path("data/raw/blimp.zip"))
    ap.add_argument(
        "--full-blimp",
        action="store_true",
        help="Score all 67000 pairs once using the tiny model.",
    )
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        test = Path(tmp)
        create(test / "raw")
        assets = test / "assets"
        run(
            "prepare_data.py",
            "--tiny",
            "--babylm",
            test / "raw",
            "--blimp",
            args.blimp,
            "--output",
            assets,
        )
        for scheme in ("sp_adamw", "mup_adamw", "sp_muon", "mup_muon"):
            out = test / scheme
            run(
                "train.py",
                "--tiny",
                "--device",
                "cpu",
                "--scheme",
                scheme,
                "--output",
                out,
                "--assets",
                assets,
                "--max-updates",
                3,
            )
            info = json.loads((out / "run_config.json").read_text())
            if info["completed_updates"] != 3:
                raise RuntimeError("Short run failed")
        run(
            "evaluate_blimp.py",
            "--checkpoint",
            out / "step_3.pt",
            "--device",
            "cpu",
            "--assets",
            assets,
            "--blimp",
            args.blimp,
            "--batch-size",
            64,
            "--output",
            test / "eval",
            *([] if args.full_blimp else ["--limit-pairs", 2]),
        )
        result = json.loads((test / "eval/summary.json").read_text())
        if (
            result["n_pairs"] != (67000 if args.full_blimp else 134)
            or result["n_phenomena"] != 12
        ):
            raise RuntimeError("Unexpected evaluation coverage")
        print("CPU smoke test passed. The tiny-model scores are not research results.")


if __name__ == "__main__":
    main()
