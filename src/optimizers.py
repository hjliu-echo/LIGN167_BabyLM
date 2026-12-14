"""GPT-2-specific SP/muP AdamW/Muon adapters, with explicit Linear geometry.

Conv1D -> Linear transposes storage, retaining fused QKV as ONE [3d,d] matrix.
muP uses the GPT-2 reference at base_width128: hidden std/sqrt(m), constant
embedding/readout std, MuReadout forward1/m. No implicit rescaling on restore.
"""

from dataclasses import asdict, replace
from functools import lru_cache

import mup
import torch
from mup import MuReadout, set_base_shapes
from torch import nn

import muon_upstream as gpt2_muon_vendor
from transformers.pytorch_utils import Conv1D
from model import GPT2ProjectConfig, build_gpt2_sp_model, gpt2_adamw_groups

GPT2_SCHEMES = ("sp_adamw", "mup_adamw", "mup_muon")
EXTENSION_SCHEMES = (*GPT2_SCHEMES, "sp_muon")
MUP_SCHEMES = ("mup_adamw", "mup_muon")
MUON_SCHEMES = ("mup_muon", "sp_muon")


def gpt2_linearize(model):
    for name, module in list(model.named_modules()):
        if not isinstance(module, Conv1D):
            continue
        if not name.startswith("backbone.transformer.h."):
            raise ValueError("Unexpected Conv1D outside hidden blocks: " + name)
        parent_name, field = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        replacement = nn.Linear(
            module.weight.shape[0],
            module.weight.shape[1],
            bias=True,
            device=module.weight.device,
            dtype=module.weight.dtype,
        )
        with torch.no_grad():
            replacement.weight.copy_(module.weight.T)
            replacement.bias.copy_(module.bias)
        setattr(parent, field, replacement)
    return model


def gpt2_hidden_matrix(name, p):
    return name.startswith("backbone.transformer.h.") and p.ndim == 2


@lru_cache(maxsize=16)
def gpt2_reference_shapes(cfg_json, base_width):
    import json

    cfg = GPT2ProjectConfig(**json.loads(cfg_json))
    with torch.random.fork_rng(devices=[]):
        models = [
            gpt2_linearize(build_gpt2_sp_model(replace(cfg, d_model=w), 0, "cpu"))
            for w in [base_width, 2 * base_width]
        ]
        return tuple({n: p.shape for n, p in m.named_parameters()} for m in models)


def gpt2_attach_shapes(model, base_width):
    import json

    cfg = replace(model.cfg, d_model=base_width)
    base, delta = gpt2_reference_shapes(
        json.dumps(asdict(cfg), sort_keys=True), base_width
    )
    set_base_shapes(model, base, delta=delta, rescale_params=False)
    return model


def build_gpt2_scheme(
    cfg,
    scheme="mup_adamw",
    seed=11,
    base_width=128,
    device="cpu",
    initialize_scaling=True,
):
    if scheme not in EXTENSION_SCHEMES:
        raise ValueError(scheme)
    if scheme in MUON_SCHEMES and str(device).startswith("cuda"):
        if torch.cuda.get_device_capability(device)[0] < 8:
            raise RuntimeError("Muon requires native BF16: use L4/A100")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = gpt2_linearize(build_gpt2_sp_model(cfg, seed, "cpu"))
        m = cfg.d_model / base_width
        if scheme in MUP_SCHEMES:
            old = model.backbone.lm_head
            head = MuReadout(cfg.d_model, cfg.vocab_size, bias=False, output_mult=1.0)
            with torch.no_grad():
                head.weight.copy_(old.weight)
            model.backbone.lm_head = head
            gpt2_attach_shapes(model, base_width)
            if initialize_scaling:
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if gpt2_hidden_matrix(name, p):
                            p.mul_(m**-0.5)
    model = model.to(device)
    if scheme in MUP_SCHEMES:
        gpt2_attach_shapes(model, base_width)
    model.parametrization_spec = {
        "family": "gpt2_part1_task18_linear_v1",
        "scheme": scheme,
        "base_width": base_width,
        "seed": seed,
        "width_multiplier": m,
        "hidden_init_multiplier": m**-0.5 if scheme in MUP_SCHEMES else 1.0,
        "readout_forward_multiplier": 1 / m if scheme in MUP_SCHEMES else 1.0,
        "readout_stored_std": 0.02,
        "qkv_policy": "fused_whole_matrix",
        "conv1d_converted_to_linear": True,
        "restore_rescales_saved_weights": False,
    }
    return model


def build_gpt2_optimizer(
    model,
    adam_lr=9e-4,
    muon_lr=0.02,
    weight_decay=0.0,
    betas=(0.9, 0.999),
    eps=1e-8,
    fused_adamw=False,
):
    scheme = model.parametrization_spec["scheme"]
    if adam_lr <= 0 or muon_lr <= 0 or weight_decay < 0:
        raise ValueError("Invalid optimizer hyperparameters")
    if scheme in ["sp_adamw", "mup_adamw"]:
        impl = torch.optim.AdamW if scheme == "sp_adamw" else mup.MuAdamW
        kwargs = {"fused": True} if fused_adamw else {"foreach": False}
        opt = impl(
            gpt2_adamw_groups(model, weight_decay),
            lr=adam_lr,
            betas=tuple(betas),
            eps=eps,
            **kwargs,
        )
        # Task40 fixes the nominal coefficient after MuAdamW's width scaling.
        for group in opt.param_groups:
            if group["weight_decay"] > 0.0:
                group["weight_decay"] = weight_decay
    else:
        hidden = {}
        readout = []
        aux = []
        for name, p in model.named_parameters():
            if gpt2_hidden_matrix(name, p):
                correction = min(1.0, p.shape[0] / p.shape[1]) ** 0.5
                hidden.setdefault(correction, []).append(p)
            elif name == "backbone.lm_head.weight":
                readout.append(p)
            else:
                aux.append(p)
        groups = [
            dict(
                params=params,
                lr=muon_lr * c,
                weight_decay=weight_decay,
                momentum=0.95,
                use_muon=True,
            )
            for c, params in sorted(hidden.items(), reverse=True)
        ]
        groups.extend(
            [
                dict(
                    params=readout,
                    lr=adam_lr,
                    weight_decay=weight_decay,
                    betas=tuple(betas),
                    eps=eps,
                    use_muon=False,
                ),
                dict(
                    params=aux,
                    lr=adam_lr,
                    weight_decay=0.0,
                    betas=tuple(betas),
                    eps=eps,
                    use_muon=False,
                ),
            ]
        )
        opt = gpt2_muon_vendor.SingleDeviceMuonWithAuxAdam(groups)

    return opt
