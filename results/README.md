# Archived measurements

- `seed_blimp_by_epoch.csv` contains 36 records from four schemes, seeds 11/22/33 and epochs 3/4/5.
- `matrix_2x2_epochs_seed33.csv` contains the 20 epoch summaries for seed 33. The gap is balanced dev NLL minus fixed training-probe NLL.
- `seed_comparison.csv` contains the 12 original run summaries, including the first measured dev NLL at or below 4.8, training-only minutes and the recorded hardware and PyTorch version.

Accuracies are fractions. NLL is in nats per token. All tables here come from the original experiments. New runs default to the separate runs directory.
