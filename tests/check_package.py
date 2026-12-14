"""Static provenance and dataset consistency checks; no GPU dependencies."""
from pathlib import Path
import hashlib
import csv
import json
import ast
import itertools

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "src" / "source_hashes.json").read_text())
for name, digest in manifest.items():
    assert hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest() == digest, name
for p in ROOT.rglob("*.py"):
    ast.parse(p.read_text(), filename=str(p))
with (ROOT / "results" / "seed_blimp_by_epoch.csv").open() as f:
    rows = list(csv.DictReader(f))
expected = set(itertools.product(["sp_adamw", "sp_muon", "mup_adamw", "mup_muon"],
                                 ["11", "22", "33"], ["3", "4", "5"]))
assert len(rows) == 36 and {(r["scheme"], r["seed"], r["epoch"]) for r in rows} == expected
assert all(int(r["step"]) == 1816 * int(r["epoch"]) for r in rows)
assert all(float(r["dropout"]) == .1 and float(r["weight_decay"]) == .05 for r in rows)
assert all(0 <= float(r["full_67_accuracy"]) <= 1 for r in rows)
with (ROOT / "results" / "matrix_2x2_epochs_seed33.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 20
assert {(r["scheme"], int(r["epoch"])) for r in rows} == set(itertools.product(
    ["sp_adamw", "sp_muon", "mup_adamw", "mup_muon"], range(1, 6)))
print(f"PASS: {len(manifest)} original source-file hashes; Python syntax; archived 36 BLiMP and 20 epoch records.")
