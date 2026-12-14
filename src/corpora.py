"""Read local corpus ZIPs or extracted directories, without extracting arbitrary paths."""

import json
from contextlib import contextmanager
from pathlib import PurePosixPath
from zipfile import ZipFile

from data import BLIMP_IDS, SOURCE_INFO


@contextmanager
def members(path):
    if path.is_dir():
        yield (
            (PurePosixPath(p.relative_to(path).as_posix()), p.read_bytes)
            for p in path.rglob("*")
            if p.is_file()
        )
    else:
        with ZipFile(path) as z:
            yield (
                (PurePosixPath(n), lambda n=n: z.read(n))
                for n in z.namelist()
                if not n.endswith("/")
            )


def stage_babylm(path, dest):
    required = {
        f"{split}/{name}.{suffix}"
        for split, suffix in [("babylm_10M", "train"), ("babylm_dev", "dev")]
        for name in SOURCE_INFO
    }
    with members(path) as entries:
        for name, read in entries:
            key = "/".join(name.parts[-2:])
            if key in required and "__MACOSX" not in name.parts:
                target = dest / key
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(read())
                required.remove(key)
    if required:
        raise FileNotFoundError(
            "Use the 2023 BabyLM archive. Missing: " + ", ".join(sorted(required))
        )


def load_blimp(path, monitor_only=False):
    tasks = {}
    with members(path) as entries:
        for name, read in entries:
            if (
                name.suffix != ".jsonl"
                or name.name.startswith(".")
                or "__MACOSX" in name.parts
            ):
                continue
            if (
                len(name.parts) > 1
                and name.parent.name != "data"
                and "data" in name.parts
            ):
                continue
            uid = name.stem
            if monitor_only and uid not in BLIMP_IDS:
                continue
            rows = [json.loads(line) for line in read().splitlines() if line.strip()]
            if not rows or "UID" not in rows[0]:
                continue
            if (
                uid in tasks
                or len(rows) != 1000
                or len({str(r["pairID"]) for r in rows}) != 1000
                or any(
                    r["UID"] != uid or not r["sentence_good"] or not r["sentence_bad"]
                    for r in rows
                )
            ):
                raise ValueError(
                    f"Expected 1,000 unique pairs for {uid}. Check the BLiMP download."
                )
            tasks[uid] = rows
    if not set(BLIMP_IDS) <= tasks.keys() or (not monitor_only and len(tasks) != 67):
        raise ValueError(
            f"Found {len(tasks)} tasks. Use the original BLiMP data/ folder or repository ZIP."
        )
    return dict(sorted(tasks.items()))
