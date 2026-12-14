# Environment records

The original training runs used Google Colab with an NVIDIA L4, PyTorch
`2.14.1+cu130`, CUDA build `13.0`, BF16 autocast, Flash SDPA on full batches
and math SDPA on padded training batches and for BLiMP. The pure AdamW
arms used fused updates. The two Muon arms used the single-device mixed
optimizer in `src/muon_upstream.py`. See the license in `third_party/`.

* `original_run.json` is the Task 46 experiment plan from the SP + AdamW arm.
  It includes all four configurations, seed 33 initial weight digests,
  peak learning rates, the training probe, evaluation steps and source hashes.
* `original_assets.json` is the Task 17 asset report. It records NumPy
  2.4.6 and tokenizers 0.21.4 during data preparation. Its input hashes
  refer to original files. Archive layout and derived container hashes
  can differ when rebuilding directly from raw data.
* `original-pins.txt` lists the six packages explicitly pinned in all three
  notebooks. The original install cells also name fallback versions for
  missing packages only (PyYAML 6.0.2, filelock 3.18.0, packaging 24.2,
  requests 2.32.3, tqdm 4.67.1, fsspec 2025.3.2). They do not establish
  which of those versions were present. The exact Python patch release,
  GPU driver and a complete training-runtime pip freeze were unavailable.
* `core.txt` and the root requirements file describe a portable setup.
  The CPU checks used Python 3.12.16, PyTorch 2.7.1+cpu, NumPy 2.3.5,
  pandas 2.2.3, matplotlib 3.10.8 and the six original pins.
  The slim installation in the README avoids the optional vision stack.
  For historical preprocessing use NumPy 2.4.6 in a separate environment
  with tokenizers 0.21.4. Choose a PyTorch build compatible with your GPU.

Keep a record of each new environment with `python -m pip freeze > runs/packages.txt`
after creating the runs directory. Numerical results can depend on the backend,
library builds and hardware even with identical seeds.
