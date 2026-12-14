"""Training step, learning-rate schedule and balanced validation."""

import math
import random
import time
from dataclasses import asdict

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from data import FullStrictSmallData
from model import GPT2ProjectConfig, gpt2_token_loss_sum
from optimizers import build_gpt2_optimizer, build_gpt2_scheme
from runtime import amp_context, synchronize


class TrainingData(FullStrictSmallData):
    def __init__(self, root):
        super().__init__(root)
        self.cfg = self.config
        self.context = self.cfg["context_length"]
        self.global_batch = self.cfg["sequences_per_update"]
        self.tokens_per_epoch = self.report["train_target_tokens_total"]
        self.validation = {
            pool: (x.reshape(-1, self.context), y.reshape(-1, self.context))
            for pool, (x, y) in self.validation.items()
        }

    def train_batch(self, step, order):
        x, y, batch_id, pool = super().train_batch(step, order)
        return (
            torch.from_numpy(x.astype(np.int64)),
            torch.from_numpy(y.astype(np.int64)),
            batch_id,
            pool,
        )


def attention(backend):
    return sdpa_kernel(
        SDPBackend.FLASH_ATTENTION if backend == "flash" else SDPBackend.MATH
    )


def schedule(step, total, cfg):
    warmup = max(1, math.ceil(total * cfg.warmup_ratio))
    if step < warmup:
        return (step + 1) / warmup
    fraction = min(1.0, (step - warmup) / max(1, total - warmup))
    return cfg.minimum_lr_ratio + (1 - cfg.minimum_lr_ratio) * 0.5 * (
        1 + math.cos(math.pi * fraction)
    )


def update(state, cfg, data, policy):
    device = torch.device(cfg.device)
    x, y, batch_id, pool = data.train_batch(state["step"], cfg.order)
    model, opt = state["model"], state["optimizer"]
    model.train()
    opt.zero_grad(set_to_none=True)
    synchronize(device)
    started = time.perf_counter()
    total_loss = 0.0
    target_count = int((y != -100).sum())
    micro = policy["micro_batch_size"]
    # Flash eligibility can differ for batches with padding masks. Keep the
    # optimized backend for full batches and use the validated math path on tails.
    backend = "math" if bool((y == -100).any()) else policy["attention_backend"]
    for start in range(0, len(x), micro):
        xx = x[start : start + micro].to(device)
        yy = y[start : start + micro].to(device)
        if not bool((yy != -100).any()):
            continue
        with attention(backend), amp_context(device, cfg.precision):
            loss, n = gpt2_token_loss_sum(model(xx), yy)
            normalized = loss / target_count
        if not bool(torch.isfinite(normalized)):
            raise RuntimeError("Nonfinite training loss")
        normalized.backward()
        total_loss += float(loss.detach())

    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg.clip_norm, error_if_nonfinite=True
    )
    lr = opt.param_groups[0]["lr"]
    opt.step()
    state["scheduler"].step()
    synchronize(device)
    elapsed = time.perf_counter() - started
    state["step"] += 1
    state["consumed_tokens"] += target_count
    state["train_seconds"] += elapsed
    return {
        "step": state["step"],
        "epoch": state["step"] / data.updates_per_epoch,
        "batch_id": batch_id,
        "pool": pool,
        "sequences": len(x),
        "target_tokens": target_count,
        "consumed_tokens": state["consumed_tokens"],
        "train_nll": total_loss / target_count,
        "learning_rate": lr,
        "gradient_norm_before_clip": float(norm),
        "clipped": bool(norm > cfg.clip_norm),
        "train_seconds": elapsed,
        "attention_backend_used": backend,
    }


@torch.no_grad()
def validation(state, cfg, data, policy):
    device = torch.device(cfg.device)
    state["model"].eval()
    synchronize(device)
    started = time.perf_counter()
    row = {
        "step": state["step"],
        "epoch": state["step"] / data.updates_per_epoch,
        "consumed_tokens": state["consumed_tokens"],
    }
    for pool in ["A", "B"]:
        x, y = data.validation[pool]
        limit = len(x)
        total = count = 0
        batch = min(cfg.eval_batch_size, policy["micro_batch_size"])
        for start in range(0, limit, batch):
            xx = torch.from_numpy(
                x[start : min(start + batch, limit)].astype(np.int64)
            ).to(device)
            yy = torch.from_numpy(
                y[start : min(start + batch, limit)].astype(np.int64)
            ).to(device)
            with (
                attention(policy["attention_backend"]),
                amp_context(device, cfg.precision),
            ):
                loss, n = gpt2_token_loss_sum(state["model"](xx), yy)
            total += float(loss)
            count += n
        row["nll_" + pool] = total / count
        row["tokens_" + pool] = count
    row["nll_balanced"] = (row["nll_A"] + row["nll_B"]) / 2
    synchronize(device)
    row["eval_seconds"] = time.perf_counter() - started
    state["eval_seconds"] += row["eval_seconds"]
    return row


def model_config(cfg, data, width=None):
    ids = data.report["special_token_ids"]
    return GPT2ProjectConfig(
        vocab_size=data.cfg["vocab_size"],
        context_length=data.context,
        n_layers=cfg.layers,
        d_model=cfg.width if width is None else width,
        head_dim=64,
        dropout=cfg.dropout,
        embedding_dropout=cfg.embedding_dropout,
        attention_dropout=cfg.attention_dropout,
        bos_token_id=ids["<|bos|>"],
        eos_token_id=ids["<|eos|>"],
        pad_token_id=ids["<|pad|>"],
    )


def new_state(cfg, data, policy, total, initialize_scaling=True):
    mc = model_config(cfg, data)
    model = build_gpt2_scheme(
        mc,
        cfg.scheme,
        cfg.init_seed,
        cfg.base_width,
        cfg.device,
        initialize_scaling=initialize_scaling,
    )
    opt = build_gpt2_optimizer(
        model,
        cfg.learning_rate,
        cfg.muon_lr,
        cfg.weight_decay,
        betas=cfg.adam_betas,
        eps=cfg.adam_eps,
        fused_adamw=policy["fused_adamw"],
    )
    peaks = [g["lr"] for g in opt.param_groups]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: schedule(s, total, cfg)
    )
    random.seed(cfg.runtime_seed)
    np.random.seed(cfg.runtime_seed)
    torch.manual_seed(cfg.runtime_seed)
    return {
        "model": model,
        "optimizer": opt,
        "scheduler": scheduler,
        "scaler": torch.amp.GradScaler("cuda", enabled=False),
        "precision": cfg.precision,
        "step": 0,
        "consumed_tokens": 0,
        "train_seconds": 0.0,
        "eval_seconds": 0.0,
        "io_seconds": 0.0,
        "model_config": asdict(mc),
        "peak_lrs": peaks,
        "horizon": total,
        "group_weight_decays": [g["weight_decay"] for g in opt.param_groups],
    }
