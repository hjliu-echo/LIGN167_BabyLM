"""Reproduce aggregate statistics and paired contrasts from archived CSVs.

No model training or GPU is necessary. These are actual recorded results,
not output of the reconstructed training script.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = ["sp_adamw", "sp_muon", "mup_adamw", "mup_muon"]
SEEDS = [11, 22, 33]

def analyze():
    df = pd.read_csv(ROOT / "results" / "seed_blimp_by_epoch.csv")
    assert len(df) == 36 and not df.duplicated(["scheme", "seed", "epoch"]).any()
    assert set(map(tuple, df[["scheme", "seed", "epoch"]].to_numpy())) == {
        (s, k, e) for s in SCHEMES for k in SEEDS for e in (3, 4, 5)}
    assert (df["dropout"] == .1).all() and (df["weight_decay"] == .05).all()
    df["blimp_percent"] = df["full_67_accuracy"] * 100
    df["new63_percent"] = df["new_63_accuracy"] * 100
    aggregate = df.groupby(["scheme", "epoch"])[["dev_nll", "blimp_percent", "new63_percent"]].agg(["mean", "std"]).reindex(SCHEMES, level=0)
    final = df[df.epoch == 5].set_index(["scheme", "seed"])
    contrasts = {}
    for label, a, b in [("Muon - AdamW (SP)", "sp_muon", "sp_adamw"),
                        ("Muon - AdamW (muP)", "mup_muon", "mup_adamw"),
                        ("muP - SP (AdamW)", "mup_adamw", "sp_adamw"),
                        ("muP - SP (Muon)", "mup_muon", "sp_muon")]:
        diffs = final.loc[a, ["dev_nll", "blimp_percent"]] - final.loc[b, ["dev_nll", "blimp_percent"]]
        contrasts[label] = diffs.mean()
    contrast_table = pd.DataFrame(contrasts).T
    interaction = contrast_table.loc["muP - SP (Muon)"] - contrast_table.loc["muP - SP (AdamW)"]
    return df, aggregate, contrast_table, interaction

if __name__ == "__main__":
    _, a, c, i = analyze()
    print("Means and sample SD, epochs 3-5:\n", a.round(4).to_string())
    print("\nMean paired contrasts at epoch 5 (BLiMP in percentage points):\n", c.round(4).to_string())
    print("\nDifference-in-differences:\n", i.round(4).to_string())
