"""BLiMP scoring and optional log-probability comparison."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from runtime import amp_context


@torch.no_grad()
def next_log_probs(model, prefixes, lengths, device, precision, batch_size=16):
    model.eval()
    result = []
    for start in range(0, len(prefixes), batch_size):
        sizes = np.asarray(lengths[start : start + batch_size], dtype=np.int64)
        x = torch.from_numpy(
            np.asarray(
                prefixes[start : start + batch_size, : int(sizes.max())], dtype=np.int64
            )
        ).to(device)
        with sdpa_kernel(SDPBackend.MATH), amp_context(device, precision):
            logits = model(x)
        selected = logits[
            torch.arange(len(x), device=device),
            torch.as_tensor(sizes - 1, device=device),
        ]
        result.append(selected.float().log_softmax(-1).cpu().numpy())
    output = np.concatenate(result)
    return output


@torch.no_grad()
def sentence_log_probs(
    model, tokenizer, sentences, bos, pad, context, device, precision, batch_size=16
):
    """Sum every sentence token once; exclude added BOS/EOS/PAD. Long text uses sliding context."""
    model.eval()
    encoded = [
        e.ids for e in tokenizer.encode_batch(sentences, add_special_tokens=False)
    ]
    if not all(encoded):
        raise ValueError("Cannot score an empty sentence")
    scores = np.zeros(len(encoded), dtype=np.float64)
    short = [i for i, ids in enumerate(encoded) if len(ids) <= context]
    for offset in range(0, len(short), batch_size):
        indices = short[offset : offset + batch_size]
        width = max(len(encoded[i]) for i in indices)
        x = torch.full((len(indices), width), pad, dtype=torch.long, device=device)
        targets = torch.full_like(x, -100)
        for row, index in enumerate(indices):
            ids = encoded[index]
            size = len(ids)
            x[row, :size] = torch.tensor([bos] + ids[:-1], device=device)
            targets[row, :size] = torch.tensor(ids, device=device)
        with sdpa_kernel(SDPBackend.MATH), amp_context(device, precision):
            logits = model(x)
        per_token = -F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape_as(targets)
        values = per_token.sum(-1).cpu().numpy()
        for index, value in zip(indices, values):
            scores[index] = float(value)
    for index, ids in enumerate(encoded):
        if len(ids) <= context:
            continue
        # Each token is predicted from up to context preceding tokens, including BOS where available.
        total = 0.0
        for offset in range(0, len(ids), batch_size):
            positions = range(offset, min(offset + batch_size, len(ids)))
            windows = [([bos] + ids[:position])[-context:] for position in positions]
            lengths = np.asarray([len(w) for w in windows])
            prefixes = np.full((len(windows), int(lengths.max())), pad, dtype=np.int64)
            for row, window in enumerate(windows):
                prefixes[row, : len(window)] = window
            logp = next_log_probs(
                model, prefixes, lengths, device, precision, batch_size
            )
            total += float(
                logp[
                    np.arange(len(windows)),
                    np.asarray(ids[offset : offset + len(windows)]),
                ].sum(dtype=np.float64)
            )
        scores[index] = total
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite sentence score")
    return scores, np.asarray([len(ids) for ids in encoded])


def symmetric_kl(logp_a, logp_b, pool=None, chunk_size=128):
    if logp_a.shape != logp_b.shape or logp_a.ndim != 2:
        raise ValueError("Expected aligned log-probability matrices")
    values = []
    for start in range(0, len(logp_a), chunk_size):
        a = torch.as_tensor(logp_a[start : start + chunk_size], dtype=torch.float64)
        b = torch.as_tensor(logp_b[start : start + chunk_size], dtype=torch.float64)
        # Algebraically equal to 0.5*(KL(p||q)+KL(q||p)); nonnegative term by term.
        values.append((0.5 * ((a.exp() - b.exp()) * (a - b)).sum(-1)).numpy())
    per_position = np.concatenate(values)
    result = {
        "mean": float(per_position.mean()),
        "positions": len(per_position),
        "vocabulary_size": logp_a.shape[1],
        "units": "nats",
        "directions": "mean of both KL directions",
    }
    if pool is not None:
        for pool_id, name in [(0, "A"), (1, "B")]:
            result[f"pool_{name}"] = float(
                per_position[np.asarray(pool) == pool_id].mean()
            )
    return result


def score_pairs(model, tokenizer, rows, device, precision, batch_size):
    sentences = [r[k] for r in rows for k in ("sentence_good", "sentence_bad")]
    scores, lengths = sentence_log_probs(
        model,
        tokenizer,
        sentences,
        model.cfg.bos_token_id,
        model.cfg.pad_token_id,
        model.cfg.context_length,
        device,
        precision,
        batch_size,
    )
    return scores[::2] - scores[1::2], lengths


def score_monitor(model, tokenizer, tasks, device, precision, batch_size=8):
    decisions = {}
    for uid, rows in tasks.items():
        margins, _ = score_pairs(model, tokenizer, rows, device, precision, batch_size)
        decisions[uid] = {str(r["pairID"]): bool(m > 0) for r, m in zip(rows, margins)}
    return decisions
