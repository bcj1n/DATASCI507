import torch
from torch import nn


class SpectralMLP(nn.Module):
    def __init__(self, n_outputs, hidden_dims=(64, 128),
                 activation="silu", n_inputs=3):
        """
        Args:
            n_outputs (int): number of wavelength bins for the output layer
        """
        super().__init__()
        activations = {
            "silu": nn.SiLU,
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid,
        }

        if activation not in activations:
            raise ValueError(f"Unsupported activation: {activation}")
        if not hidden_dims or any(width <= 0 for width in hidden_dims):
            raise ValueError("Provide positive hidden-layer widths")

        self.config = {
            "n_inputs": n_inputs,
            "n_outputs": n_outputs,
            "hidden_dims": list(hidden_dims),
            "activation": activation,
        }

        layers = []
        previous_width = n_inputs
        for width in hidden_dims:
            layers.extend([
                nn.Linear(previous_width, width),
                activations[activation](),
            ])
            previous_width = width

        # Linear output: centered log-luminosities can have either sign.
        layers.append(nn.Linear(previous_width, n_outputs))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def load_model(checkpoint_path, device="cpu"):
    """Restore a model from a checkpoint containing its architecture."""
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True,
    )
    model = SpectralMLP(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint["preprocessing"]
