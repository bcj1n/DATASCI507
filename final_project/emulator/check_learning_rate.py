"""Reproducible validation-only LR checks for the 8,192-spectrum baseline."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from emulator.data import SpectrumData
from emulator.models import SpectralMLP


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[507])
    parser.add_argument('--max-epochs', type=int, default=1500)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / 'configs/learning_curve/baseline_n8192.json').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = SpectrumData(root / config['dataset'], splits=('train', 'validation'))
    assert len(data['train']) == 8192
    loss_fn = nn.MSELoss()

    def setup(seed, lr):
        torch.manual_seed(seed)
        model = SpectralMLP(len(data.wave), config['hidden_dims'], config['activation'])
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loaders = data.loaders(config['batch_size'], seed)
        return model, optimizer, loaders

    @torch.inference_mode()
    def validate(model, loader):
        model.eval()
        return sum(loss_fn(model(x), y).item() * len(x) for x, y in loader) / len(loader.dataset)

    metadata = dict(config=config, seeds=args.seeds, max_epochs=args.max_epochs,
                    torch_version=str(torch.__version__), num_threads=4, device='cpu',
                    train_size=len(data['train']), validation_size=len(data['validation']),
                    plateau=dict(factor=0.5, patience=25, threshold=1e-4, min_lr=1e-6),
                    note='Fresh models and identical seeded batches; no test data loaded.')
    (args.output / 'settings.json').write_text(json.dumps(metadata, indent=2))

    # ExponentialLR implements a short range test; it is a diagnostic, not selection evidence.
    model, optimizer, loaders = setup(args.seeds[0], 1e-6)
    steps = 384
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=(0.1 / 1e-6) ** (1 / (steps - 1)))
    sweep, average, best = [], 0., float('inf')
    for step in range(steps):
        if step % len(loaders['train']) == 0:
            batches = iter(loaders['train'])
        x, y = next(batches)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        value = loss.item()
        if not np.isfinite(value):
            break
        average = 0.98 * average + 0.02 * value
        smoothed = average / (1 - 0.98 ** (step + 1))
        sweep.append(dict(step=step + 1, lr=optimizer.param_groups[0]['lr'],
                          batch_mse=value, smoothed_mse=smoothed))
        if step > 20 and smoothed > 4 * best:
            break
        best = min(best, smoothed)
        loss.backward()
        optimizer.step()
        scheduler.step()
    write_csv(args.output / 'range_test.csv', sweep)
    print(f'Range test: {len(sweep)} steps, last LR {sweep[-1]["lr"]:.3g}', flush=True)

    results = []
    for seed in args.seeds:
        for lr, adaptive in [(3e-4, False), (1e-3, False), (3e-3, False), (1e-3, True)]:
            name = f'seed{seed}_lr{lr:g}_' + ('plateau' if adaptive else 'fixed')
            model, optimizer, loaders = setup(seed, lr)
            scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **metadata['plateau'])
                         if adaptive else None)
            history, best, best_epoch, stale = [], float('inf'), 0, 0
            start = time.perf_counter()
            for epoch in range(1, args.max_epochs + 1):
                model.train()
                total = 0.
                used_lr = optimizer.param_groups[0]['lr']
                for x, y in loaders['train']:
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(model(x), y)
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * len(x)
                val = validate(model, loaders['validation'])
                if not np.isfinite(val):
                    raise RuntimeError(f'Nonfinite validation MSE: {name}, epoch {epoch}')
                history.append(dict(epoch=epoch, lr=used_lr, train_mse=total / len(data['train']),
                                    validation_mse=val))
                if val < best:
                    best, best_epoch, stale = val, epoch, 0
                else:
                    stale += 1
                if scheduler:
                    scheduler.step(val)
                if epoch % 50 == 0:
                    write_csv(args.output / f'{name}.csv', history)
                    print(f'{name}: epoch {epoch}, best {best:.6g}, LR {used_lr:g}', flush=True)
                if stale > config['patience']:
                    break
            write_csv(args.output / f'{name}.csv', history)
            results.append(dict(name=name, seed=seed, initial_lr=lr, scheduler='plateau' if adaptive else 'fixed',
                                best_validation_mse=best, best_epoch=best_epoch, epochs=epoch,
                                final_lr=used_lr, seconds=time.perf_counter() - start))
            write_csv(args.output / 'summary.csv', results)
            print(json.dumps(results[-1]), flush=True)


if __name__ == '__main__':
    main()
