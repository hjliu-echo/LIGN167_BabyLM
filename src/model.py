"""Decoder initialized from scratch. Training targets are already shifted."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel


@dataclass(frozen=True)
class GPT2ProjectConfig:
    vocab_size: int = 16384
    context_length: int = 256
    n_layers: int = 12
    d_model: int = 768
    head_dim: int = 64
    ff_multiplier: int = 4
    position_capacity: int = 1024
    dropout: float = 0.0
    embedding_dropout: float = 0.0
    attention_dropout: float = 0.0
    bos_token_id: int = 2
    eos_token_id: int = 3
    pad_token_id: int = 0

    def to_hf(self):
        if self.d_model % self.head_dim or self.context_length > self.position_capacity:
            raise ValueError("Invalid head dimension or position capacity")
        if any(
            not 0 <= p < 1
            for p in (self.dropout, self.embedding_dropout, self.attention_dropout)
        ):
            raise ValueError("Dropout probabilities must be in [0, 1)")
        config = GPT2Config(
            vocab_size=self.vocab_size,
            n_positions=self.position_capacity,
            n_embd=self.d_model,
            n_layer=self.n_layers,
            n_head=self.d_model // self.head_dim,
            n_inner=self.ff_multiplier * self.d_model,
            activation_function="gelu_new",
            resid_pdrop=self.dropout,
            embd_pdrop=self.embedding_dropout,
            attn_pdrop=self.attention_dropout,
            layer_norm_epsilon=1e-5,
            initializer_range=0.02,
            tie_word_embeddings=False,
            scale_attn_weights=True,
            scale_attn_by_inverse_layer_idx=False,
            reorder_and_upcast_attn=False,
            use_cache=False,
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
        )
        config._attn_implementation = "sdpa"
        return config


class GPT2ProjectLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # Constructor from configuration initializes random weights locally.
        self.backbone = GPT2LMHeadModel(cfg.to_hf())

    def forward(self, input_ids):
        if input_ids.ndim != 2 or input_ids.size(1) > self.cfg.context_length:
            raise ValueError("Project inputs must fit the frozen training context")
        attention_mask = input_ids.ne(self.cfg.pad_token_id)
        return self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        ).logits


def gpt2_expected_parameters(cfg):
    d = cfg.d_model
    f = cfg.ff_multiplier
    return (
        cfg.n_layers * ((4 + 2 * f) * d * d + (9 + f) * d)
        + 2 * d
        + cfg.position_capacity * d
        + 2 * cfg.vocab_size * d
    )


def build_gpt2_sp_model(cfg, init_seed=11, device="cpu"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(init_seed)
        model = GPT2ProjectLM(cfg)
    return model.to(device)


def gpt2_adamw_groups(model, weight_decay=0.01):
    # GPT-2 calls its embeddings wte/wpe; the old 'embed' name rule is insufficient.
    embedding_ids = {
        id(model.backbone.transformer.wte.weight),
        id(model.backbone.transformer.wpe.weight),
    }
    decay = []
    no_decay = []
    for p in model.parameters():
        (no_decay if p.ndim < 2 or id(p) in embedding_ids else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def gpt2_token_loss_sum(logits, targets):
    # Frozen assets already provide shifted x/y. Do not pass these y as HF labels.
    count = int((targets != -100).sum())
    if not count:
        raise ValueError("No valid targets")
    total = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return total, count
