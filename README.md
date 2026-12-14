# BabyLM · Parameterization and optimizer choice

This LIGN 167 project compares standard parameterization (SP) and maximal update parameterization (μP) with AdamW and Muon. The experiment trains a GPT-2 decoder from scratch on BabyLM 2023 Strict-Small and evaluates it on BLiMP.

| Goal                                                       | Start here                                                                      |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------- |
| Reproduce the tables and figures from the original exports | [Analysis notebook](notebooks/01_results_analysis.ipynb) or section 1            |
| Train from public data                                     | [Training notebook](notebooks/02_training_and_evaluation.ipynb) or sections 2–5 |
| Inspect the original Colab code                            | [Tasks 17, 40, 41 and 46](notebooks/original/)                                   |
| Check the original runtime and dependency pins             | [Environment records](environment/)                                              |

Run every command from the repository root. The public scripts require no Google Drive mount, previous experiment folders, pretrained weights or private data bundles.

## 1. Rebuild the published summaries on CPU

```bash
python -m pip install pandas==2.2.3 matplotlib==3.10.8
python scripts/analyze_results.py
python scripts/make_figures.py --output runs/archived_figures
```

This reads the [original CSV files](results/) and prints means, sample standard deviations and paired contrasts. The figures use these same measurements. To obtain fresh measurements, follow the training steps.

## 2. Install the training environment

The original runs used a single NVIDIA L4 with BF16 and Flash SDPA. A GPU with native BF16 support is recommended for the full experiment. 

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r environment/core.txt
python -m pip install --no-deps mup==1.0.0
python scripts/check_initialization.py
```

The last step is an optional CPU check of the four full-size model initializations and peak learning rates for seed 33. A mismatch is diagnostic. The training script does not require these hashes.

Alternatively, `python -m pip install -r requirements.txt` installs a portable stack with the vision dependencies declared by mup. Use one setup in a clean environment. For the original six pins, runtime details and known gaps, see [environment/README.md](environment/README.md).

## 3. Download two archives manually

Create `data/raw/` under the repository and save the following files there. Respect the upstream terms for each dataset. Neither corpus is redistributed.

| Source                                                                                                                                                                     | Save as                      |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| [BabyLM 2023 archive](https://babylm.github.io/archive_2023.html) · [dataset ZIP](https://media.githubusercontent.com/media/babylm/babylm.github.io/main/babylm_data.zip)   | `data/raw/babylm_data.zip` |
| [BLiMP](https://github.com/alexwarstadt/blimp) · [ZIP at the recorded revision](https://github.com/alexwarstadt/blimp/archive/3e56b06fcabca9b30822fc66435fca6b1aa40bb1.zip) | `data/raw/blimp.zip`       |

Keep the ZIPs compressed. The script reads the ten `babylm_10M/*.train` files and their `babylm_dev/*.dev` counterparts. It ignores the 100M split and the test set. For extracted data, pass `--babylm /path/to/babylm_data --blimp /path/to/blimp/data` to preparation and pass the same `--blimp` path to evaluation or the matrix runner.

**Optional CPU test.** After downloading BLiMP, run `python tests/smoke.py`. It builds synthetic training text, trains each small model for three updates, reloads a checkpoint and scores two pairs per task. Add `--full-blimp` to score all 67,000 pairs with the small test model. These scores only test the software.

## 4. Build the training data

```bash
python scripts/prepare_data.py
```

The script writes a byte-level BPE tokenizer, packed input and target arrays, batch schedules, evaluation splits and an asset report to `data/processed/`. It fits BPE on the retained training lines only. It removes empty lines and exact normalized within-line matches to sentences in the four monitored BLiMP paradigms. Repeated training lines are retained. The entire 67-task benchmark was not used for filtering.

The original run retained 9,963,103 words, with 8,411,142 targets in pool A and 6,462,592 in pool B. Look for **14,873,734 targets and 1,816 updates per epoch**. Compare the tokenizer digest and counts printed after preprocessing. If they differ, review the 2023 split, archive revision and package versions before comparing metrics. A different corpus can change the training horizon.

## 5. Train and evaluate

**One model.** For example, train μP + Muon with seed 11 and evaluate its fifth epoch.

```bash
python scripts/train.py --scheme mup_muon --seed 11
python scripts/evaluate_blimp.py --checkpoint runs/seed11/mup_muon/epoch_5.pt
```

The model directory contains the run configuration, training and validation logs, monitor decisions and model weights at epochs 3, 4 and 5. Substitute `epoch_3.pt` or `epoch_4.pt` for earlier checkpoints. The evaluator writes `summary.json`, `task_scores.csv` and `phenomenon_scores.csv` under the corresponding `blimp_epoch_*` folder. It also rechecks saved monitor decisions if available. To rerun a model use a fresh `--output` folder.

**All reported configurations.** Run this after preprocessing. It starts its own 12 fits in `runs/matrix/`, evaluates 36 checkpoints and creates fresh CSVs and figures. Allow about 16 GB for the FP32 weights alone, plus space for data, logs and the environment.

```bash
python scripts/run_matrix.py
```

The matrix runner reuses completed jobs under the same root. For new inputs or settings, use a new `--root`. To recover from interruption, move the incomplete model folder elsewhere and rerun. Public checkpoints store model weights for evaluation only. They do not restore an interrupted optimizer step.

For a short GPU check, use `python scripts/train.py --scheme sp_adamw --seed 11 --max-updates 3 --output runs/check`. If Flash SDPA is unavailable use `--backend math`. Reduce the microbatch with `--micro-batch-size 4`.

## Experimental details

The [configuration](configs/main_experiment.json) specifies seeds 11, 22 and 33, 12 layers, width 768, 12 heads, a 16,384-entry vocabulary, untied embeddings, and 111,008,256 parameters. Each update processes 32 sequences of length 256 with four microbatches of eight. Tail padding uses ignored targets. Five epochs give 9,080 updates and 74,368,670 valid target presentations on the original corpus. The learning rate warms up for 91 steps and follows cosine decay to 25% of peak. Dropout is 0.10 for embeddings, attention and residuals. Weight decay is 0.05 on hidden matrices and the output matrix.

| Scheme        | Hidden matrix optimizer and peak LR | Other groups  |
| ------------- | ----------------------------------- | ------------- |
| `sp_adamw`  | AdamW 0.00015                       | AdamW 0.00015 |
| `mup_adamw` | μP AdamW 0.00015                   | AdamW 0.0009  |
| `sp_muon`   | Muon 0.005 / 0.0025                 | AdamW 0.00015 |
| `mup_muon`  | Muon 0.005 / 0.0025                 | AdamW 0.0009  |

The two Muon rates follow the matrix aspect ratio. Dev NLL averages the two pool NLLs, each measured on 131,072 sampled targets. The fixed training probe uses 512 sequences per pool. BLiMP accuracy counts a pair as correct when the grammatical sentence has a strictly higher sum of token log probabilities. BOS supplies initial context. EOS and padding are excluded. Long sentences use sliding context. The full score includes 67 tasks of 1,000 pairs each. The 63-task score removes the four monitored paradigms entirely. The monitor uses 200 pairs per paradigm with split seed 303.

## Verification scope

The portable code was checked on CPU with synthetic training text, real BLiMP data and the original result exports. Seed 33 initial weights and peak learning rates matched all four archived full-size configurations. A tiny model completed five epochs and full BLiMP scoring. Full BabyLM preprocessing and all 12 GPU fits have not been repeated for this release. Treat the archived scores as reference measurements. The original notebooks retain their internal checks and paths for provenance. The runnable scripts omit those dependencies.

See [third-party credits](third_party/README.md) for the vendored Muon implementation. BLiMP is by Warstadt et al. and distributed upstream under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
