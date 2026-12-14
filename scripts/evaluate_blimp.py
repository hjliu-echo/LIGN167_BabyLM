"""Score all 67 BLiMP paradigms with the recovered project's sentence scorer.

This standalone driver accepts saved model checkpoints from the repackaged
training script or compatible original project checkpoints. The exact
original final-task evaluation notebooks were not available.
"""
import argparse
import csv
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from common import CONFIG

def load_blimp(path):
    tasks = {}
    with ZipFile(path) as archive:
        for entry in archive.namelist():
            name = PurePosixPath(entry)
            if name.suffix != ".jsonl" or name.name.startswith(".") or "__MACOSX" in name.parts:
                continue
            uid = name.stem
            rows = [json.loads(line) for line in archive.read(entry).splitlines() if line.strip()]
            assert uid not in tasks and len(rows) == len({str(r["pairID"]) for r in rows}) == 1000
            assert all(r["UID"] == uid and r["sentence_good"] and r["sentence_bad"] for r in rows)
            assert len({r["linguistics_term"] for r in rows}) == 1
            tasks[uid] = rows
    assert len(tasks) == 67 and sum(map(len, tasks.values())) == 67000
    return dict(sorted(tasks.items()))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--blimp-zip", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        ap.error("Choose a new, empty output folder")
    import torch
    import numpy as np
    from tokenizers import Tokenizer
    from gpt2_gpu_pilot import digest_file
    from gpt2_project import GPT2ProjectConfig
    from gpt2_part1_adapters import build_gpt2_scheme
    from evaluate_gpt2_pilot import BLIMP_EVAL_IDS, sentence_log_probs

    asset = CONFIG["frozen_assets"]
    assert digest_file(args.blimp_zip) == asset["blimp_zip_sha256"], "Wrong BLiMP archive"
    assert digest_file(args.assets / "tokenizer.json") == asset["tokenizer_sha256"]
    tokenizer = Tokenizer.from_file(str(args.assets / "tokenizer.json"))
    bos = tokenizer.token_to_id("<|bos|>")
    pad = tokenizer.token_to_id("<|pad|>")
    assert tokenizer.get_vocab_size() == 16384 and bos is not None and pad is not None
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a CUDA GPU with BF16 support, as in the original evaluation.")
    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = GPT2ProjectConfig(**checkpoint["model_config"])
    spec = checkpoint["parametrization_spec"]
    model = build_gpt2_scheme(cfg, spec["scheme"], spec["seed"], spec["base_width"],
                              device, initialize_scaling=False)
    assert model.parametrization_spec == spec
    model.load_state_dict(checkpoint["model"])
    step = int(checkpoint["step"])
    del checkpoint
    model.eval()
    tasks = load_blimp(args.blimp_zip)
    assert set(BLIMP_EVAL_IDS) <= set(tasks)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for uid, rows in tasks.items():
        sentences = [s for row in rows for s in (row["sentence_good"], row["sentence_bad"])]
        scores, lengths = sentence_log_probs(
            model, tokenizer, sentences, bos, pad, cfg.context_length,
            device, "bf16", args.batch_size)
        margins = scores[::2] - scores[1::2]
        raw = rows[0]["linguistics_term"]
        phenomenon = "argument_structure" if raw == "s-selection" else raw
        records.append({"UID": uid, "phenomenon": phenomenon, "pairs": len(rows),
            "correct": int(np.count_nonzero(margins > 0)),
            "ties": int(np.count_nonzero(margins == 0)),
            "accuracy": float(np.mean(margins > 0)),
            "mean_margin": float(margins.mean()),
            "sentences_over_context": int(np.count_nonzero(lengths > cfg.context_length))})
        print(uid, records[-1]["accuracy"], flush=True)
    with (args.output / "task_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {"scheme": spec["scheme"], "seed": spec["seed"], "step": step,
               "checkpoint_sha256": digest_file(args.checkpoint),
               "full_67_accuracy": sum(r["correct"] for r in records) / 67000,
               "new_63_accuracy": sum(r["correct"] for r in records if r["UID"] not in BLIMP_EVAL_IDS) / 63000,
               "n_tasks": len(records), "n_pairs": sum(r["pairs"] for r in records)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)

if __name__ == "__main__":
    main()
