"""Generate local synthetic BabyLM-format files for software tests only."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import SOURCE_INFO


def create(root):
    for split, ext in [("babylm_10M", "train"), ("babylm_dev", "dev")]:
        (root / split).mkdir(parents=True, exist_ok=True)
        for name in SOURCE_INFO:
            (root / split / f"{name}.{ext}").write_text(
                "".join(
                    f"The little cat saw a yellow train near the station. {name} {i} reads books.\n"
                    for i in range(12)
                ),
                encoding="utf-8",
            )


if __name__ == "__main__":
    create(Path(sys.argv[1]))
