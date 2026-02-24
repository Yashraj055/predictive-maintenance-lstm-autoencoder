from typing import Tuple
import torch
import torch.nn as nn
import numpy as np
import os

# Device Handling

def get_device() -> torch.device:
  
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")

# Encoder

class LSTMEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_layers: int = 1,
        dropout: float = 0.0
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.fc = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        _, (h_n, _) = self.lstm(x)

        last_hidden = h_n[-1]
        latent = self.fc(last_hidden)

        return latent
    
# Decoder

class LSTMDecoder(nn.Module):

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        output_dim: int,
        seq_len: int,
        num_layers: int = 1,
        dropout: float = 0.0
    ):
        super().__init__()

        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.fc = nn.Linear(latent_dim, hidden_dim)

        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:

        hidden = self.fc(z)
        repeated = hidden.unsqueeze(1).repeat(1, self.seq_len, 1)

        decoded, _ = self.lstm(repeated)
        reconstruction = self.output_layer(decoded)

        return reconstruction

# Autoencoder

class LSTMAutoencoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        seq_len: int,
        num_layers: int = 1,
        dropout: float = 0.0
    ):
        super().__init__()

        self.encoder = LSTMEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            dropout=dropout
        )

        self.decoder = LSTMDecoder(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            output_dim=input_dim,
            seq_len=seq_len,
            num_layers=num_layers,
            dropout=dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        z = self.encoder(x)
        reconstructed = self.decoder(z)
        return reconstructed

# Loss And Anomly Scoring

def reconstruction_loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    reduction: str = "mean"
) -> torch.Tensor:

    loss = (x - x_hat) ** 2

    if reduction == "mean":
        return loss.mean()

    if reduction == "none":
        return loss.mean(dim=(1, 2))

    raise ValueError("Invalid reduction type")

def anomaly_score(
    x: torch.Tensor,
    x_hat: torch.Tensor
) -> np.ndarray:

    with torch.no_grad():
        error = (x - x_hat) ** 2
        score = error.mean(dim=(1, 2))

    return score.cpu().numpy()

# Model Save and Load

def save_model(
    model: nn.Module,
    save_path: str
) -> None:

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)


def load_model(
    model: nn.Module,
    load_path: str,
    device: torch.device
) -> nn.Module:

    if not os.path.exists(load_path):
        raise FileNotFoundError(load_path)

    model.load_state_dict(
        torch.load(load_path, map_location=device)
    )

    model.to(device)
    model.eval()
    return model

# Standalone Sanity Check

if __name__ == "__main__":

    print("Running model sanity check...")

    device = get_device()

    batch_size = 8
    seq_len = 30
    input_dim = 10

    dummy_data = torch.randn(
        batch_size,
        seq_len,
        input_dim
    ).to(device)

    model = LSTMAutoencoder(
        input_dim=input_dim,
        hidden_dim=64,
        latent_dim=16,
        seq_len=seq_len,
        num_layers=2,
        dropout=0.1
    ).to(device)

    output = model(dummy_data)

    assert output.shape == dummy_data.shape

    loss = reconstruction_loss(dummy_data, output)
    scores = anomaly_score(dummy_data, output)

    print("Output shape:", output.shape)
    print("Loss:", loss.item())
    print("Scores shape:", scores.shape)
    print("Model sanity check passed.")