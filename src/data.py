"""Build train-only BPE, sampled dev streams and fixed batch permutations."""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["RAYON_NUM_THREADS"] = "1"

import gzip
import hashlib
import json
import random
import unicodedata
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]
BLIMP_IDS = [
    "regular_plural_subject_verb_agreement_1",
    "distractor_agreement_relative_clause",
    "determiner_noun_agreement_1",
    "anaphor_number_agreement",
]
# Nominal source weights are metadata only. Use every retained line.
SOURCE_INFO = {
    "aochildes": ("A", 4),
    "bnc_spoken": ("A", 10),
    "switchboard": ("A", 1),
    "open_subtitles": ("A", 30),
    "qed": ("A", 10),
    "cbt": ("B", 6),
    "children_stories": ("B", 4),
    "gutenberg": ("B", 10),
    "wikipedia": ("B", 10),
    "simple_wikipedia": ("B", 15),
}


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def canonical_text(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


class PhraseMatcher:
    """Aho-Corasick boolean matcher, including matches embedded within a line."""

    def __init__(self, phrases):
        self.edges, self.fail, self.hit = [{}], [0], [False]
        for phrase in sorted(set(phrases)):
            if not phrase:
                continue
            state = 0
            for char in phrase:
                if char not in self.edges[state]:
                    self.edges[state][char] = len(self.edges)
                    self.edges.append({})
                    self.fail.append(0)
                    self.hit.append(False)
                state = self.edges[state][char]
            self.hit[state] = True
        queue = deque(self.edges[0].values())
        while queue:
            state = queue.popleft()
            for char, child in self.edges[state].items():
                queue.append(child)
                fallback = self.fail[state]
                while fallback and char not in self.edges[fallback]:
                    fallback = self.fail[fallback]
                self.fail[child] = self.edges[fallback].get(char, 0)
                self.hit[child] |= self.hit[self.fail[child]]

    def contains(self, text):
        state = 0
        for char in text:
            while state and char not in self.edges[state]:
                state = self.fail[state]
            state = self.edges[state].get(char, 0)
            if self.hit[state]:
                return True
        return False


@dataclass(frozen=True)
class FullStrictSmallConfig:
    vocab_size: int = 16384
    context_length: int = 256
    sequences_per_update: int = 32
    epochs: int = 5
    validation_tokens_per_pool: int = 131072
    observations_per_pool: int = 512
    data_seed: int = 20261115
    order_seed: int = 202
    eval_seed: int = 303


def fss_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def fss_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def fss_pack(tokens, context, batch, bos, pad):
    """Every token is a target once; final padding is masked, never repeated."""
    n = len(tokens)
    size = context * batch
    capacity = ((n + size - 1) // size) * size
    x = np.full(capacity, pad, dtype=np.uint16)
    y = np.full(capacity, -100, dtype=np.int32)
    x[0] = bos
    x[1:n] = tokens[:-1]
    y[:n] = tokens
    return x.reshape(-1, batch, context), y.reshape(-1, batch, context)


def fss_schedules(a_count, b_count, epochs, seed):
    schedules = {k: [] for k in ["mix", "a_then_b", "b_then_a"]}
    for epoch in range(epochs):
        rng = np.random.default_rng(seed + epoch)
        a = rng.permutation(a_count)
        b = rng.permutation(b_count) + a_count
        orders = {
            "a_then_b": np.concatenate([a, b]),
            "b_then_a": np.concatenate([b, a]),
        }
        orders["mix"] = rng.permutation(orders["a_then_b"])
        for key, order in orders.items():
            schedules[key].append(order)
    return {k: np.stack(v) for k, v in schedules.items()}


class FullStrictSmallData:
    """Numpy-only data interface for future trainers; variable pool counts supported."""

    def __init__(self, root):
        self.root = Path(root)
        self.report = json.loads((self.root / "asset_report.json").read_text())
        self.config = self.report["config"]
        self.train = {}
        self.validation = {}
        for pool in ["A", "B"]:
            for section, dest in [
                ("train", self.train),
                ("validation", self.validation),
            ]:
                dest[pool] = tuple(
                    np.load(
                        self.root / f"{section}_{pool}_{part}.npy",
                        mmap_mode="r",
                        allow_pickle=False,
                    )
                    for part in ["inputs", "targets"]
                )
        with np.load(self.root / "schedules.npz", allow_pickle=False) as z:
            self.orders = {k: z[k].copy() for k in z.files}
        self.a_batches = len(self.train["A"][0])
        self.b_batches = len(self.train["B"][0])
        self.updates_per_epoch = self.a_batches + self.b_batches

    def train_batch(self, step, order="mix"):
        epoch, cursor = divmod(step, self.updates_per_epoch)
        batch_id = int(self.orders[order][epoch, cursor])
        pool = "A" if batch_id < self.a_batches else "B"
        index = batch_id if pool == "A" else batch_id - self.a_batches
        x, y = self.train[pool]
        return x[index].copy(), y[index].copy(), batch_id, pool


def build_assets(corpus_root, build, cfg, phrases, inputs):
    fingerprint = dict(
        config=asdict(cfg),
        inputs=inputs,
        tokenizers=tokenizers.__version__,
        numpy=np.__version__,
    )
    asset_id = fss_hash(fingerprint)[:16]
    matcher = PhraseMatcher(phrases)
    cleaned = {}
    stats = {}
    for source, (pool, _) in SOURCE_INFO.items():
        records = []
        stat = {
            "pool": pool,
            "raw_lines": 0,
            "raw_words": 0,
            "empty": 0,
            "blimp_overlap_removed": 0,
            "retained_lines": 0,
            "retained_words": 0,
        }
        with (corpus_root / f"babylm_10M/{source}.train").open(
            encoding="utf-8"
        ) as stream:
            for line_id, line in enumerate(stream, 1):
                text = line.strip()
                stat["raw_lines"] += 1
                stat["raw_words"] += len(text.split())
                norm = canonical_text(text)
                if not norm:
                    stat["empty"] += 1
                    continue
                if matcher.contains(norm):
                    stat["blimp_overlap_removed"] += 1
                    continue
                words = len(text.split())
                stat["retained_words"] += words
                records.append(
                    (line_id, text, hashlib.sha256(norm.encode()).hexdigest(), words)
                )
        if not records:
            raise ValueError(f"No usable training lines in {source}")
        stat["retained_lines"] = len(records)
        stats[source] = stat
        seed = cfg.data_seed + int(hashlib.sha256(source.encode()).hexdigest()[:8], 16)
        random.Random(seed).shuffle(records)
        cleaned[source] = records
        print("Source", source, stat, flush=True)
    tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS[1]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL_TOKENS,
        show_progress=False,
    )
    print("Fitting BPE on ALL retained training text only...", flush=True)
    tokenizer.train_from_iterator(
        (r[1] for records in cleaned.values() for r in records),
        trainer,
        length=sum(len(r) for r in cleaned.values()),
    )
    if tokenizer.get_vocab_size() != cfg.vocab_size:
        raise ValueError(
            "Insufficient data for requested BPE vocabulary. For the test fixture, use --tiny."
        )
    tokenizer.save(str(build / "tokenizer.json"))
    ids = {s: tokenizer.token_to_id(s) for s in SPECIAL_TOKENS}
    pool_stats = {}
    source_tokens = {}
    for pool in ["A", "B"]:
        values = []
        with gzip.open(
            build / f"train_{pool}_selection.jsonl.gz", "wt", encoding="utf-8"
        ) as spans:
            for source in SOURCE_INFO:
                if SOURCE_INFO[source][0] != pool:
                    continue
                records = cleaned[source]
                start_source = len(values)
                for start in range(0, len(records), 512):
                    chunk = records[start : start + 512]
                    encodings = tokenizer.encode_batch(
                        [r[1] for r in chunk], add_special_tokens=False
                    )
                    for record, encoding in zip(chunk, encodings):
                        tokens = encoding.ids + [ids["<|eos|>"]]
                        if min(tokens) < 3:
                            raise ValueError(
                                "Raw text contains reserved control-token spelling; inspect before building"
                            )
                        begin = len(values)
                        values.extend(tokens)
                        spans.write(
                            json.dumps(
                                {
                                    "source": source,
                                    "line_id": record[0],
                                    "normalized_sha256": record[2],
                                    "start": begin,
                                    "stop": len(values),
                                    "words": record[3],
                                    "kept_tokens": len(tokens),
                                }
                            )
                            + "\n"
                        )
                source_tokens[source] = len(values) - start_source
        tokens = np.asarray(values, dtype=np.uint16)
        del values
        np.save(build / f"train_{pool}_tokens.npy", tokens, allow_pickle=False)
        x, y = fss_pack(
            tokens,
            cfg.context_length,
            cfg.sequences_per_update,
            ids["<|bos|>"],
            ids["<|pad|>"],
        )
        for part, array in [("inputs", x), ("targets", y)]:
            np.save(build / f"train_{pool}_{part}.npy", array, allow_pickle=False)
        pool_stats[pool] = {
            "target_tokens": len(tokens),
            "batches": len(x),
            "padding_targets": int((y == -100).sum()),
            "words": sum(
                s["retained_words"] for s in stats.values() if s["pool"] == pool
            ),
        }
        print("Full pool", pool, pool_stats[pool], flush=True)
    del cleaned
    # Fixed dev sample by uniformly shuffled text lines within each pool. No test fitting/scoring.
    for pool in ["A", "B"]:
        records = []
        for source in SOURCE_INFO:
            if SOURCE_INFO[source][0] != pool:
                continue
            with (corpus_root / f"babylm_dev/{source}.dev").open(
                encoding="utf-8"
            ) as stream:
                records.extend(
                    (source, i, text.strip())
                    for i, text in enumerate(stream, 1)
                    if text.strip()
                )
        random.Random(cfg.eval_seed + ord(pool)).shuffle(records)
        selected = []
        with gzip.open(
            build / f"validation_{pool}_selection.jsonl.gz", "wt", encoding="utf-8"
        ) as spans:
            for start in range(0, len(records), 512):
                chunk = records[start : start + 512]
                for record, enc in zip(
                    chunk,
                    tokenizer.encode_batch(
                        [r[2] for r in chunk], add_special_tokens=False
                    ),
                ):
                    unit = enc.ids + [ids["<|eos|>"]]
                    take = min(
                        len(unit), cfg.validation_tokens_per_pool - len(selected)
                    )
                    begin = len(selected)
                    selected.extend(unit[:take])
                    spans.write(
                        json.dumps(
                            {
                                "source": record[0],
                                "line_id": record[1],
                                "start": begin,
                                "stop": len(selected),
                                "kept_tokens": take,
                                "unit_tokens": len(unit),
                            }
                        )
                        + "\n"
                    )
                    if len(selected) == cfg.validation_tokens_per_pool:
                        break
                if len(selected) == cfg.validation_tokens_per_pool:
                    break
        if len(selected) < cfg.validation_tokens_per_pool:
            raise ValueError(f"Insufficient dev text in pool {pool}")
        x, y = fss_pack(
            np.asarray(selected, dtype=np.uint16),
            cfg.context_length,
            cfg.sequences_per_update,
            ids["<|bos|>"],
            ids["<|pad|>"],
        )
        for part, array in [("inputs", x), ("targets", y)]:
            np.save(build / f"validation_{pool}_{part}.npy", array, allow_pickle=False)
    a, b = pool_stats["A"]["batches"], pool_stats["B"]["batches"]
    np.savez(build / "schedules.npz", **fss_schedules(a, b, cfg.epochs, cfg.order_seed))
    prefixes = []
    lengths = []
    targets = []
    pools = []
    blocks = []
    positions = []
    rng = np.random.default_rng(cfg.eval_seed)
    for pool_index, pool in enumerate(["A", "B"]):
        x = np.load(build / f"validation_{pool}_inputs.npy").reshape(
            -1, cfg.context_length
        )
        y = np.load(build / f"validation_{pool}_targets.npy").reshape(
            -1, cfg.context_length
        )
        eligible = np.flatnonzero(
            (y.reshape(-1) != -100) & (np.arange(y.size) % 512 >= 15)
        )
        # Task 17 kept offsets originally sampled with 512-token blocks.
        for flat in rng.choice(eligible, cfg.observations_per_pool, replace=False):
            block, pos = divmod(int(flat), cfg.context_length)
            length = pos + 1
            prefix = np.full(cfg.context_length, ids["<|pad|>"], dtype=np.uint16)
            prefix[:length] = x[block, :length]
            prefixes.append(prefix)
            lengths.append(length)
            targets.append(y[block, pos])
            pools.append(pool_index)
            blocks.append(block)
            positions.append(pos)
    np.savez(
        build / "observations.npz",
        prefix_ids=np.stack(prefixes),
        prefix_lengths=np.array(lengths),
        target_ids=np.array(targets),
        pool=np.array(pools),
        validation_sequence_id=np.array(blocks),
        target_position=np.array(positions),
    )
    report = {
        "status": "PASS",
        "asset_id": asset_id,
        "schema": "full_strict_small_v1",
        "fingerprint": fingerprint,
        "config": asdict(cfg),
        "special_token_ids": ids,
        "tokenizer_sha256": file_sha256(build / "tokenizer.json"),
        "source_statistics": stats,
        "source_target_tokens": source_tokens,
        "pools": pool_stats,
        "train_target_tokens_total": sum(
            s["target_tokens"] for s in pool_stats.values()
        ),
        "raw_words": sum(s["raw_words"] for s in stats.values()),
        "retained_words": sum(s["retained_words"] for s in stats.values()),
        "updates_per_epoch": a + b,
        "updates_total": cfg.epochs * (a + b),
        "full_batch_targets": cfg.context_length * cfg.sequences_per_update,
        "switch_updates_within_epoch": {"a_then_b": a, "b_then_a": b},
        "tokenizer_fit_all_retained_training_text": True,
        "all_training_tokens_retained": True,
        "natural_train_repetition_preserved": True,
        "blanket_holdout_line_deduplication": False,
        "holdout_overlap_audit": "Not performed: official splits retained; common-line overlap not blanket-deleted.",
        "observation_positions": len(prefixes),
        "confirmation_scored": False,
        "test_scored": False,
        "text_unit": "Source lines may be partial documents; EOS is a text-unit boundary, not a guaranteed document boundary.",
        "validation_sampling": "Seeded uniformly shuffled nonempty dev lines within each pool, fixed token cap; not full-dev evaluation.",
        "training_interface": "FullStrictSmallData; inputs uint16, targets int32 with -100 mask; tail batches have fewer valid targets.",
    }
    fss_json(build / "asset_report.json", report)
    return report
