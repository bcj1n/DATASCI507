"""Load FSPS splits with preprocessing fitted on training spectra only."""
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


class SpectrumData:
    def __init__(self, data_dir, splits=('train', 'validation', 'test')):
        self.data_dir = Path(data_dir)
        self.config = json.loads((self.data_dir / 'config.json').read_text())
        self.datasets = {}
        with h5py.File(self.data_dir / 'spectra.h5', 'r') as f:
            self.wave = f['wavelength_A'][:]
            if not np.isfinite(self.wave).all() or not (np.diff(self.wave) > 0).all():
                raise ValueError('Invalid wavelength grid')
            for split in dict.fromkeys(('train', *splits)):
                group = f[split]
                if not group['completed'][:].all():
                    raise ValueError(f'Incomplete {split} dataset')
                x = group['parameters'][:].astype(np.float64)
                flux = group['luminosity'][:].astype(np.float64)
                if len(x) == 0 or x.shape != (len(x), 3) or flux.shape != (len(x), len(self.wave)):
                    raise ValueError(f'Unexpected shapes in {split}')
                if not np.isfinite(x).all() or not np.isfinite(flux).all() or (flux <= 0).any():
                    raise ValueError(f'Invalid parameters or luminosities in {split}')
                log_flux = np.log10(flux)
                if split == 'train':
                    self.x_mean, self.x_std = x.mean(axis=0), x.std(axis=0)
                    self.y_mean = log_flux.mean(axis=0)
                    if (self.x_std <= 0).any():
                        raise ValueError('A training parameter has zero variance')
                inputs = torch.from_numpy(((x - self.x_mean) / self.x_std).astype(np.float32))
                targets = torch.from_numpy((log_flux - self.y_mean).astype(np.float32))
                self.datasets[split] = TensorDataset(inputs, targets)

    def __getitem__(self, split):
        return self.datasets[split]

    def loaders(self, batch_size=64, seed=507):
        return {split: DataLoader(dataset, batch_size=batch_size, shuffle=(split == 'train'),
                                 generator=torch.Generator().manual_seed(seed), num_workers=0)
                for split, dataset in self.datasets.items()}

    def preprocessing_state(self):
        return {'x_mean': self.x_mean.tolist(), 'x_std': self.x_std.tolist(),
                'y_mean': self.y_mean.tolist(), 'wavelength_A': self.wave.tolist(),
                'lower': self.config['lower'], 'upper': self.config['upper'],
                'coordinates': self.config['coordinates'], 'units': self.config['spectrum_units'],
                'data_dir': str(self.data_dir)}
