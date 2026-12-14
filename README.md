# Parameterization and Optimizer Choices for Small Language Models Trained on a Fixed Data Budget

**LIGN 167 Final Project — UC San Diego**

Hongjia Liu · Zhiyuan Cao · Wenchen Ye

This project studies how standard parameterization (SP), maximal update
parameterization (μP), AdamW, and Muon affect GPT-2-style language modeling
with a fixed BabyLM Strict-Small data budget.

## Experiment

Four schemes are compared across three initialization seeds (11, 22, 33):

| Scheme | AdamW / auxiliary AdamW peak LR | Muon peak LR |
|---|---:|---:|
| SP + AdamW | 1.5e-4 | — |
| SP + Muon | 1.5e-4 | 5e-3 |
| μP + AdamW | 9e-4 (base LR) | — |
| μP + Muon | 9e-4 | 5e-3 |

The model is a randomly initialized 111M-parameter GPT-2-style decoder:
12 layers, 12 heads, width 768, vocabulary 16,384, context 256. All main
runs use five epochs, dropout 0.1, weight-decay parameter 0.05, a global
batch of 32, micro-batches of eight, and a cosine schedule with a 25% floor.
The original optimizer implementation uses parameter-specific scaling.

The main experiments correspond to Task 40 (seed 11), Task 41 (seed 22),
and Task 46 (seed 33), with full 67-task BLiMP at epochs 3–5.

### Recorded final results (epoch 5, mean over three seeds)

| Scheme | Development NLL | Full BLiMP accuracy |
|---|---:|---:|
| SP + AdamW | 4.364 | 66.6% |
| SP + Muon | **4.208** | 70.3% |
| μP + AdamW | 4.448 | 64.7% |
| μP + Muon | 4.213 | **71.3%** |

Muon improves both metrics under both parameterizations. The BLiMP effect
of μP depends on the optimizer. Results are descriptive, not causal claims
about parameterization alone.

## Repository structure

- `src/`: original project implementation modules recovered byte-for-byte
  from the embedded source of Task 33; see `source_hashes.json`.
- `configs/`: main experimental settings and known frozen-asset identities.
- `scripts/`: portable preparation, training, BLiMP evaluation, analysis
  and figure-generation entry points.
- `notebooks/`: annotated workflow and result-analysis notebooks.
- `results/`: authentic exported main results and separately labeled
  rounded efficiency numbers transcribed from the paper.
- `figures/`: actual report figures.
- `third_party/`: Muon attribution and upstream license.
- `tests/`: lightweight verification of code provenance and results.

## Reproduce the reported results (CPU-only)

The analysis works without the dataset, GPU, or trained checkpoints.

```bash
python -m pip install numpy pandas matplotlib
python scripts/analyze_results.py
python scripts/make_figures.py
python tests/check_package.py
```

Alternatively, open `notebooks/01_results_analysis.ipynb` in Jupyter.
The two original result CSVs describe the 12 completed training runs; analysis
recomputes the means, sample standard deviations, paired contrasts and
interaction. The figure script uses only these CSVs.

## Retraining and full BLiMP evaluation

These entry points are a **repackaging of the recovered Task 33 source code
using the final reported recipe**. They are not the exact original Task
40/41/46 notebooks. The original final drivers, run manifests and raw
timing logs were not available when packaging. Full retraining has not been
executed in this repackaged environment. Do not claim bit-for-bit reproduction
without comparing the original final-task configurations and source hashes.

Install a CUDA-enabled PyTorch build suitable for your GPU, followed by
`pip install -r requirements.txt`. The original experiments used bfloat16
on an NVIDIA L4. Python 3.10+ is required by the code. The dependencies are
the recovered model/tokenizer pins plus general requirements; this is not a
complete historical environment lock.

### Data

Use the original BabyLM 2023 Strict-Small project assets, not the 100M track
or earlier 5M-token pilot. BabyLM raw data and BLiMP are available from their
original projects:

- https://babylm.github.io/archive_2023.html
- https://github.com/alexwarstadt/blimp

The original frozen asset directory `data/processed/full_strict_small_v1/a42987ea3051d68a/`
contains `asset_report.json` and `assets.tar.gz` and must be made available
from the experiment archive. The known hash values are recorded in
`configs/main_experiment.json`. No raw data or model weights are redistributed.

```bash
python scripts/prepare_data.py unpack \
  --bundle-dir /path/to/a42987ea3051d68a \
  --work-dir data/frozen
```

The recovered preprocessing implementation is also available via
`python scripts/prepare_data.py build --help`. It expects the original
`data/raw/babylm_2023/babylm_data.zip`, its `archive_manifest.json`, four
monitored BLiMP JSONL files plus their `manifest.json` under `data/raw/blimp/`,
and the corresponding original monitor/confirmation
`*_split.json` under `data/processed/blimp/`. Its cleaning rule is explicit
in the source (empty-line and monitored BLiMP substring filtering, no blanket
dev/test-line deletion). Use the frozen bundle rather than assuming a rebuilt
bundle or the earlier preprocessing snapshot is byte-identical. Review
the final paper's cleaning description against the frozen asset report.

### Training example

```bash
python scripts/train.py --assets data/frozen/assets --scheme sp_muon \
  --seed 11 --output runs/sp_muon_seed11
```

Run the same command for the four schemes and all three seeds, changing the
output directory. The wrapper applies the final settings in
`configs/main_experiment.json`; it records its configuration, timing and
NLL logs and saves weights at epochs 3–5. Use `--max-updates 1` for a
short GPU smoke run; this is not a formal training result.
If available, pass the original Task 29 sampled train-probe indices to
`--train-probe-indices` to calculate the fixed-training-subset NLL and
generalization gap. The historical AdamW fused execution policy should be
checked before enabling `--fused-adamw`.

### BLiMP

Obtain the original BLiMP zip used in the project (the hash is in the config).
For example:

```bash
python scripts/evaluate_blimp.py \
  --assets data/frozen/assets \
  --checkpoint runs/sp_muon_seed11/step_009080_model.pt \
  --blimp-zip /path/to/BLiMP_3e56b06f.zip \
  --output runs/sp_muon_seed11_blimp_epoch5
```

This evaluates all 67,000 minimal pairs, scoring the sum of next-token log
probabilities. It saves individual task results and aggregate accuracy.
Evaluation of the archived monitor-pair agreement is not reproduced by the
standalone driver without the original monitor logs.

## Exploratory data-order study

The earlier three-seed data-order study is a separate exploratory appendix
in the paper. The original Part II notebooks/results were not accessible
for this package. The recovered assets implementation supports mixed,
A-then-B and B-then-A orders, and the original symmetric KL function is
available in `src/evaluate_gpt2_pilot.py` (with a convenience
`scripts/compare_predictions.py` interface). New training with different
orders using the final recipe is not a reproduction of the earlier
unregularized Part II experiments.

## Provenance and release notes

Archive results come from the latest ACL report's data exports. The source
snapshot was recovered from an earlier notebook and has verified individual
SHA-256 hashes. The new command-line wrappers and annotated notebooks were
organized with AI assistance and should be checked against original final
notebooks before claiming full reproducibility. No pretrained weights,
private paths, account credentials, full corpora, or checkpoints are included.
The final paper PDF is submitted separately.

Before making this course-project repository public, confirm that all group
members agree to publication and verify any course-specific sharing rules.

## References and acknowledgments

- BabyLM 2023: https://aclanthology.org/2023.conll-babylm.1/
- BLiMP: https://aclanthology.org/2020.tacl-1.25/
- μP: https://github.com/microsoft/mup
- Muon: https://github.com/KellerJordan/Muon
- GPT-2 and Transformers: https://github.com/huggingface/transformers

See `third_party/MUON_LICENSE.txt` for the license of the vendored Muon code.
