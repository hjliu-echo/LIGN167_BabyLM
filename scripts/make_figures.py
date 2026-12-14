"""Make the paper figures from the exported result CSVs.

Inputs (copied from Drive runs/.../matrix/seed33_nvidia_l4_flash_70b609a1/):
  results/seed_blimp_by_epoch.csv      3 seeds x 4 schemes x epochs 3-5
  results/matrix_2x2_epochs_seed33.csv seed 33, every epoch, train/dev NLL

Run:  python make_figures.py   (writes PDFs into figures/)
"""

import csv
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--results", type=Path, default=HERE / "results")
ap.add_argument("--output", type=Path, default=HERE / "figures")
args = ap.parse_args()
OUT = args.output
OUT.mkdir(exist_ok=True, parents=True)

SCHEMES = ["sp_adamw", "sp_muon", "mup_adamw", "mup_muon"]
LABEL = {
    "sp_adamw": "SP + AdamW",
    "sp_muon": "SP + Muon",
    "mup_adamw": "μP + AdamW",
    "mup_muon": "μP + Muon",
}
COLOR = {
    "sp_adamw": "#4C72B0",
    "sp_muon": "#55A868",
    "mup_adamw": "#8172B2",
    "mup_muon": "#C44E52",
}
STYLE = {"sp_adamw": "-", "sp_muon": "-", "mup_adamw": "--", "mup_muon": "--"}

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)


def read(name):
    with open(args.results / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


seed_rows = read("seed_blimp_by_epoch.csv")
epoch_rows = read("matrix_2x2_epochs_seed33.csv")


def seed_stats(scheme, epoch, key, scale=1.0):
    vals = [
        scale * float(r[key])
        for r in seed_rows
        if r["scheme"] == scheme and r["epoch"] == str(epoch)
    ]
    return st.mean(vals), st.stdev(vals), vals


# Figure 1: 2x2 interaction plot at epoch 5 (dev NLL and full BLiMP).
fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.7))
for ax, key, scale, ylabel in [
    (axes[0], "dev_nll", 1.0, "Dev NLL (↓)"),
    (axes[1], "full_67_accuracy", 100.0, "Full BLiMP acc. % (↑)"),
]:
    for param, ls in (("sp", "-"), ("mup", "--")):
        means, sds = [], []
        for opt in ("adamw", "muon"):
            m, s, _ = seed_stats(f"{param}_{opt}", 5, key, scale)
            means.append(m)
            sds.append(s)
        ax.errorbar(
            [0, 1],
            means,
            yerr=sds,
            ls=ls,
            marker="o",
            ms=3,
            capsize=2,
            color="black" if param == "sp" else "gray",
            label="SP" if param == "sp" else "μP",
        )
    ax.set_xticks([0, 1], ["AdamW", "Muon"])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel(ylabel)
axes[1].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "interaction_epoch5.pdf")
plt.close(fig)

# Figure 2: per-epoch train vs dev NLL (seed 33) -> overfitting diagnosis.
fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.7))
for s in SCHEMES:
    rows = [r for r in epoch_rows if r["scheme"] == s]
    ep = [int(r["epoch"]) for r in rows]
    axes[0].plot(
        ep,
        [float(r["dev_nll"]) for r in rows],
        STYLE[s],
        marker="o",
        ms=2.5,
        color=COLOR[s],
        label=LABEL[s],
    )
    axes[1].plot(
        ep,
        [float(r["dev_train_gap"]) for r in rows],
        STYLE[s],
        marker="o",
        ms=2.5,
        color=COLOR[s],
    )
axes[0].set_ylabel("Dev NLL")
axes[1].set_ylabel("Dev − fixed-train NLL")
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.set_xticks(range(1, 6))
axes[0].legend(frameon=False, fontsize=6)
fig.tight_layout()
fig.savefig(OUT / "epoch_curves_seed33.pdf")
plt.close(fig)

# Figure 3: full BLiMP vs epoch (3 seeds, mean +- sd).
fig, ax = plt.subplots(figsize=(3.3, 1.8))
for s in SCHEMES:
    ms, sds = zip(*[seed_stats(s, e, "full_67_accuracy", 100)[:2] for e in (3, 4, 5)])
    ax.errorbar(
        [3, 4, 5],
        ms,
        yerr=sds,
        ls=STYLE[s],
        marker="o",
        ms=3,
        capsize=2,
        color=COLOR[s],
        label=LABEL[s],
    )
ax.set_xlabel("Epoch")
ax.set_ylabel("Full BLiMP acc. (%)")
ax.set_xticks([3, 4, 5])
ax.legend(frameon=False, fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "blimp_by_epoch.pdf")
plt.close(fig)

print("Wrote", sorted(p.name for p in OUT.glob("*.pdf")))
