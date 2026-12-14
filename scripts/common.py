"""Shared paths and documented configuration for the repackaged entry points."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CONFIG = json.loads((ROOT / "configs" / "main_experiment.json").read_text())
