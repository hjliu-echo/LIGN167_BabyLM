"""Optional CPU comparison with original seed 33 weights and group LRs. No data required."""

import gc
import hashlib
import json

import numpy as np
import torch
from common import CONFIG, ROOT

from model import GPT2ProjectConfig
from optimizers import build_gpt2_optimizer, build_gpt2_scheme


def main():
    torch.set_num_threads(2)
    ref = json.loads((ROOT / "environment/original_run.json").read_text())
    c = CONFIG["training"]
    cfg = GPT2ProjectConfig(
        n_layers=c["layers"],
        d_model=c["width"],
        vocab_size=CONFIG["data"]["vocab_size"],
        context_length=CONFIG["data"]["context_length"],
        dropout=c["dropout"],
        attention_dropout=c["attention_dropout"],
        embedding_dropout=c["embedding_dropout"],
    )
    for name, params in CONFIG["schemes"].items():
        model = build_gpt2_scheme(cfg, name, 33, c["base_width"])
        opt = build_gpt2_optimizer(
            model,
            params["learning_rate"],
            params["muon_lr"],
            c["weight_decay"],
            c["adam_betas"],
            c["adam_eps"],
        )
        h = hashlib.sha256()
        for key, value in model.state_dict().items():
            h.update(key.encode())
            h.update(value.detach().numpy().tobytes())
        print(
            name,
            sum(p.numel() for p in model.parameters()),
            "parameters; original weights match:",
            h.hexdigest() == ref["initial_state_sha256"][name],
            "peak LRs match:",
            np.allclose(
                [g["lr"] for g in opt.param_groups],
                ref["selected"][name]["peak_group_lrs"],
            ),
            "weight decay:",
            [g["weight_decay"] for g in opt.param_groups],
            flush=True,
        )
        del model, opt
        gc.collect()


if __name__ == "__main__":
    main()
