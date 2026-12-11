# Training configurations

Run these commands from the DATASCI507 repository root in conda environment `general`:

```bash
# Train one configuration (filename in configs/, or an explicit JSON path).
conda run --no-capture-output -n general python final_project/emulator/train.py --config baseline.json

# Train every *.json in configs/, sequentially in filename order.
conda run --no-capture-output -n general python final_project/emulator/train.py --all

# Validate all settings and paths without training or creating run folders.
conda run -n general python final_project/emulator/train.py --all --dry-run

# Brief functionality check; the resolved config records the epoch override.
conda run --no-capture-output -n general python final_project/emulator/train.py --all --max-epochs 2 --output-dir /tmp/fsps-training-check
```

From inside `final_project/`, the module form also works:

```bash
conda run -n general python -m emulator.train --config deep128.json --dry-run
```

Use `--configs-dir PATH` for another config folder. Relative `dataset` paths in JSON are resolved against `final_project/`, independent of your current working directory. Relative command-line directory arguments and explicit config paths are relative to your working directory. A config filename that is not found there is looked up inside `--configs-dir`.

Required JSON keys: `name`, `hidden_dims`, `activation`, `batch_size`, `learning_rate`, `max_epochs`, `patience`, `seed`, `dataset`. Optional keys: `device` (default `cpu`), `num_threads` (4), and `log_every` (25). Unknown keys are rejected to catch typos. Activations currently supported by `models.py`: `silu`, `relu`, `gelu`, `tanh`, `sigmoid`.

All configurations are validated before training starts. Each run resets the random seed, constructs a fresh model and optimizer, and fits preprocessing only on training data. Validation MSE selects the saved checkpoint. The test split is not loaded during training. `patience` counts consecutive epochs without a lower validation MSE. Architecture comparisons should use multiple seeds and sufficient optimization; a two-epoch smoke run is not a performance comparison.

By default, outputs are saved in:

```text
final_project/experiments/architecture_comparison/runs/<name>_seed<seed>_<UTC timestamp>/
    config.json                 # Resolved settings, including CLI overrides
    provenance.json             # Dataset/code hashes, versions and physical settings
    best.pt                     # Weights, architecture, preprocessing and domain bounds
    history.csv                 # Per-epoch train and validation MSE
    validation_metrics.json     # Selected epoch, loss, runtime and stopping status
```

`best.pt` is an inference checkpoint compatible with `emulator.models.load_model` and `emulator.predict.SpectrumPredictor`; it does not contain optimizer state for resuming training. Every invocation creates new run folders. Existing notebooks and older checkpoints are not overwritten.

## Baseline learning-rate check (8,192 training spectra)

Run the standalone diagnostic from `final_project/` in conda environment `general`:

```bash
conda run --no-capture-output -n general python -m emulator.check_learning_rate \
  --output experiments/learning_rate_check_8192_repeat --seeds 507
```

The output directory must be new. This diagnostic reads `learning_curve/baseline_n8192.json`,
uses CPU with four threads, and loads only train and validation data. It compares fresh
Adam runs with matched initialization and shuffled batches, the configured batch size (64),
and the original early-stopping rule (stop after more than 100 non-improving epochs).
The epoch cap defaults to 1,500. It records histories and settings without saving model
checkpoints. Pass multiple `--seeds` to check sensitivity to initialization and batch order.

PyTorch `ExponentialLR` drives a preliminary 384-step range test from `1e-6` toward `0.1`.
This evolving-model sweep is a stability diagnostic, not an estimate of the best fixed LR.
`ReduceLROnPlateau` is also tested from `0.001`, with factor 0.5, patience 25,
relative threshold `1e-4`, and minimum LR `1e-6`, stepped after each validation pass.

Results in `experiments/learning_rate_check_8192/` (seed 507, PyTorch 2.15.0):

| Learning-rate setup | Best validation log10 MSE | Best epoch | Total epochs | Seconds |
| --- | ---: | ---: | ---: | ---: |
| Fixed `0.0003` | 5.25075e-6 | 1314 | 1415 | 401.0 |
| Fixed `0.001` | 6.12833e-6 | 573 | 674 | 186.5 |
| Fixed `0.003` | 4.96807e-6 | 628 | 729 | 229.1 |
| `0.001` + plateau scheduler | 6.20491e-6 | 877 | 978 | 327.0 |

The current `0.001` is stable and computationally reasonable, but is not the best
observed fixed rate: `0.003` lowers validation MSE by 18.9% at roughly 23% more
total runtime. The smaller rate improves MSE by 14.3% but takes about 2.15 times
as long. The tested plateau schedule does not help; this does not rule out other
scheduler settings. The sweep's smoothed loss rises sharply near LR 0.097.
Its minimum near 0.06 should not be used as a recommended training rate.

These are single-seed validation comparisons, not evidence of a global optimum
or a test-set improvement. There is no specified scientific error tolerance with
which to certify absolute adequacy. The existing saved baseline has validation
MSE 6.68215e-6, median per-spectrum fractional RMSE 0.414%, and 95th-percentile
fractional RMSE 1.017%; those fractional metrics belong to the existing checkpoint,
not these fresh trials. The diagnostic's independently seeded data loader differs
from the original trainer's global RNG use, so its fixed-0.001 run is a fresh control.
Baseline configuration files have not been changed.
