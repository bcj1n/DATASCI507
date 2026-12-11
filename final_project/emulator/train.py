import time
import json
import argparse
import os
import random
import numpy as np

import torch
from torch import nn
from torch.utils.data import DataLoader
from emulator.models import SpectralMLP
from emulator.data import SpectrumData

def load_config(path):
    with open(path, 'r') as f:
        config = json.load(f)
    required = {
        "name", "hidden_dims", "activation", "batch_size",
        "learning_rate", "max_epochs", "patience", "seed", "dataset",
        "device", "output_base"
    }
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing configuration keys: {sorted(missing)}")
    return config

def train(config):
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    data = SpectrumData(config["dataset"])
    loader = DataLoader(
        dataset=data["train"], 
        batch_size=config["batch_size"], 
        shuffle=True, 
        num_workers=0, # suggested for TensorDataset already in RAM
    )

    model = SpectralMLP(
        n_outputs=len(data.wave),
        hidden_dims=config["hidden_dims"],
        activation=config["activation"],
    ).to(config["device"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    loss_fn = nn.MSELoss()
    @torch.inference_mode()
    def evaluate_mse(dataset):
        model.eval()
        total = 0.0
        for x, y in DataLoader(dataset, batch_size=config["batch_size"]):
            total += loss_fn(model(x.to(config["device"])), y.to(config["device"])).item() * len(x)
        return total / len(dataset)

    output_base = config["output_base"]
    name = config["name"]
    output_dir = f"{output_base}/{name}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    else:
        raise ValueError(f"Output directory {output_dir} already exists. Please choose a different name or remove the existing directory.")
    
    
    history = []
    start = time.perf_counter()
    best_loss, stale = float("inf"), 0
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(config["device"]), y.to(config["device"])
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        train_loss = total / len(loader.dataset)
        val_loss = evaluate_mse(data["validation"])
        history.append({"epoch": epoch, "train_mse": train_loss, "validation_mse": val_loss})

        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch         
            torch.save({
                "model_config": model.config,
                "model_state_dict": model.state_dict(),
                "preprocessing": data.preprocessing_state(),
            }, f"{output_dir}/best_model.pt")
            stale = 0
        else:
            stale += 1

        if stale > config["patience"]:
            print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch})")
            break

    training_seconds = time.perf_counter() - start
    print(f"Best epoch: {best_epoch}; validation MSE: {best_loss:.3e}; time: {training_seconds:.1f} s")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="final_project/configs/baseline.json")

    args = parser.parse_args()
    config = load_config(args.config)

    train(config)

if __name__ == "__main__":
    main()
