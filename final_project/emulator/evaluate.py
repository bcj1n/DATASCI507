import argparse
import os
import json

import h5py
import numpy as np
import torch

from emulator.models import load_model
from emulator.data import SpectrumData

@torch.inference_mode()
def evaluate(model, parameters, truth, preprocessing,
             batch_size=128, device="cpu"):
    """Evaluate spectra without fitting or modifying preprocessing."""
    x = np.asarray(parameters, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)

    x_mean = np.asarray(preprocessing["x_mean"])
    x_std = np.asarray(preprocessing["x_std"])
    y_mean = np.asarray(preprocessing["y_mean"])
    wave = np.asarray(preprocessing["wavelength_A"])

    if not np.isfinite(x).all() or not np.isfinite(truth).all():
        raise ValueError("Inputs and spectra must be finite")
    if (truth <= 0).any() or (x_std <= 0).any():
        raise ValueError("Luminosities and input scales must be positive")

    model = model.to(device)
    model.eval()
    normalized = ((x - x_mean) / x_std).astype(np.float32)

    predictions = []
    for start in range(0, len(x), batch_size):
        batch = torch.from_numpy(normalized[start:start + batch_size]).to(device)
        predictions.append(model(batch).cpu().numpy())

    predicted_log = np.concatenate(predictions).astype(np.float64) + y_mean
    log_residual = predicted_log - np.log10(truth)

    # Equivalent to predicted_luminosity / true_luminosity - 1.
    relative = np.expm1(np.log(10.0) * log_residual)
    if not np.isfinite(relative).all():
        raise ValueError("Nonfinite model predictions")

    spectrum_rmse = np.sqrt(np.mean(relative**2, axis=1))
    percentiles = [2.5, 16, 50, 84, 97.5]

    metrics = {
        "n_spectra": len(x),
        "n_wavelengths": len(wave),
        "log10_mse": float(np.mean(log_residual**2)),
        "median_spectrum_fractional_rmse": float(np.median(spectrum_rmse)),
        "p95_spectrum_fractional_rmse": float(np.percentile(spectrum_rmse, 95)),
        "p99_spectrum_fractional_rmse": float(np.percentile(spectrum_rmse, 99)),
        "median_absolute_fractional_error": float(np.median(np.abs(relative))),
        "p95_absolute_fractional_error": float(np.percentile(np.abs(relative), 95)),
    }
    diagnostics = {
        "parameters": x,
        "wavelength_A": wave,
        "spectrum_fractional_rmse": spectrum_rmse,
        "residual_percentile_levels": np.array(percentiles),
        "residual_percentiles": np.percentile(relative, percentiles, axis=0),
    }
    return metrics, diagnostics

def load_raw_split(data_dir, split):
    """Raw log-parameters and luminosities, exactly as stored in spectra.h5."""
    with h5py.File(os.path.join(data_dir, "spectra.h5"), "r") as f:
        group = f[split]
        if not group["completed"][:].all():
            raise ValueError(f"Incomplete {split} split in {data_dir}")
        return group["parameters"][:], group["luminosity"][:]

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained FSPS emulator")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--device", type=str, default="cpu", help="Device for evaluation (default: cpu)")

    args = parser.parse_args()
    checkpoint_path = f"{args.run_dir}/best_model.pt"
    model, preprocessing = load_model(checkpoint_path, device=args.device)

    data_dir = preprocessing.get("data_dir", args.run_dir)
    parameters, luminosity_truth = load_raw_split(data_dir, args.split)

    metrics, diagnostics = evaluate(
        model, parameters, luminosity_truth, preprocessing,
        device=args.device
    )

    output_dir = f"{args.run_dir}/evaluations/{args.split}"
    os.makedirs(output_dir, exist_ok=True)
    for filename, content in [("metrics.json", metrics), ("diagnostics.npz", diagnostics)]:
        path = os.path.join(output_dir, filename)
        if filename.endswith(".json"):
            with open(path, "w") as f:
                json.dump(content, f, indent=2)
        elif filename.endswith(".npz"):
            np.savez_compressed(path, **content)
        print(f"Saved Evaluation {filename} to {path}")

if __name__ == "__main__":
    main()