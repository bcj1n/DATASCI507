from pathlib import Path

import numpy as np
import torch

from emulator.models import load_model


class SpectrumPredictor:
    """Predict intrinsic spectra per unit formed stellar mass."""

    def __init__(self, checkpoint_path, device="cpu"):
        self.device = torch.device(device)
        self.model, preprocessing = load_model(
            Path(checkpoint_path), device=self.device,
        )

        self.x_mean = np.asarray(preprocessing["x_mean"], dtype=np.float64)
        self.x_std = np.asarray(preprocessing["x_std"], dtype=np.float64)
        self.y_mean = np.asarray(preprocessing["y_mean"], dtype=np.float64)
        self.wave = np.asarray(preprocessing["wavelength_A"], dtype=np.float64)

        if not np.isfinite(self.x_std).all() or (self.x_std <= 0).any():
            raise ValueError("Invalid input scales in checkpoint")

    @torch.inference_mode()
    def predict(self, log_parameters, batch_size=128):
        """Return shape (N, N_lambda), including for a single input.

        Input columns:
            log10(age / Gyr), log10(tau / Gyr), log10(Z / Zsun).

        Output units:
            Lsun / Angstrom / Msun_formed.
        """
        x = np.asarray(log_parameters, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]

        if x.ndim != 2 or x.shape[1] != len(self.x_mean) or len(x) == 0:
            raise ValueError("Expected parameters with shape (3,) or (N, 3)")
        if not np.isfinite(x).all():
            raise ValueError("Parameters must be finite")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        normalized = ((x - self.x_mean) / self.x_std).astype(np.float32)
        predictions = []

        self.model.eval()
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(
                normalized[start:start + batch_size],
            ).to(self.device)

            centered_log = self.model(batch).cpu().numpy()
            log_luminosity = centered_log.astype(np.float64) + self.y_mean
            predictions.append(10.0 ** log_luminosity)

        luminosity = np.concatenate(predictions)
        if not np.isfinite(luminosity).all() or (luminosity <= 0).any():
            raise ValueError("Invalid predicted luminosity")

        return luminosity