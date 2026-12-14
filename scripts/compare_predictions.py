"""Compare full-vocabulary log-probability arrays on identical observations.

This uses the project's original symmetric KL function from the recovered
evaluation module. Use only aligned rows and identical tokenizers. It does
not recreate the original Part II training runs or their missing raw outputs.
"""
import argparse
import json
from pathlib import Path
from common import ROOT

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("first", type=Path)
    ap.add_argument("second", type=Path)
    ap.add_argument("--pool-labels", type=Path)
    args = ap.parse_args()
    import numpy as np
    from evaluate_gpt2_pilot import symmetric_kl
    a = np.load(args.first, allow_pickle=False)
    b = np.load(args.second, allow_pickle=False)
    pool = np.load(args.pool_labels, allow_pickle=False) if args.pool_labels else None
    print(json.dumps(symmetric_kl(a, b, pool=pool), indent=2))

if __name__ == "__main__":
    main()
