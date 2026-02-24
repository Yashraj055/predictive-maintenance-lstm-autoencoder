import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from config import cfg
from data_loader import load_motor_data, load_pump_data
from preprocessing import normalize_data
from windowing import create_windows
from model_autoencoder import LSTMAutoencoder, get_device, save_model
from plot_utils import plot_training_loss
from utils_logging import log_info

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def _make_dirs() -> None:
    cfg.output.model_dir.mkdir(parents=True, exist_ok=True)
    cfg.output.plot_dir.mkdir(parents=True, exist_ok=True)

def _train_one(windows: np.ndarray, save_path: str, loss_plot_path: str, title: str) -> None:
    device = get_device()

    batch_size = cfg.training.batch_size
    epochs = cfg.training.epochs
    lr = cfg.training.learning_rate

    seq_len = windows.shape[1]
    input_dim = windows.shape[2]

    x = torch.tensor(windows, dtype=torch.float32)
    dataset = TensorDataset(x)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = LSTMAutoencoder(
        input_dim=input_dim,
        hidden_dim=cfg.model.lstm_units,
        latent_dim=cfg.model.latent_dim,
        seq_len=seq_len,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    criterion = nn.MSELoss()

    losses = []
    log_info("{} training started on {}", title, device)

    for epoch in range(epochs):
        model.train()
        start = time.time()
        epoch_loss = 0.0

        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())

        scheduler.step()

        avg = epoch_loss / max(1, len(loader))
        losses.append(avg)
        elapsed = time.time() - start
        log_info("{} Epoch {}/{} loss={:.6f} time={:.2f}s", title, epoch + 1, epochs, avg, elapsed)

    save_model(model, save_path)
    plot_training_loss(losses, save_path=loss_plot_path)

    log_info("{} saved model to {}", title, save_path)
    log_info("{} saved loss plot to {}", title, loss_plot_path)

def train() -> None:
    set_seed()
    _make_dirs()

    log_info("Loading datasets")
    motor_signal = load_motor_data()   # 1D
    pump_data = load_pump_data()       # 2D

    log_info("Preparing motor windows")
    motor_norm, _ = normalize_data(motor_signal)  # returns (N,1)
    motor_norm = motor_norm.squeeze()             # back to 1D for 1D windowing
    motor_windows = create_windows(
        motor_norm,
        window_size=cfg.window.motor_window_size,
        step_size=cfg.window.motor_step_size,
    )

    _train_one(
        motor_windows,
        save_path=str(cfg.output.model_dir / "lstm_autoencoder_motor.pth"),
        loss_plot_path=str(cfg.output.plot_dir / "training_loss_motor.png"),
        title="MOTOR",
    )

    log_info("Preparing pump windows")
    #Remove any remaining NAN or Inf value before Scaling
    pump_data = np.nan_to_num(pump_data, nan=0.0, posinf=0.0, neginf=0.0)
    pump_norm, _ = normalize_data(pump_data)
    pump_norm = np.nan_to_num(pump_norm, nan=0.0, posinf=0.0, neginf=0.0)
    pump_windows = create_windows(
        pump_norm,
        window_size=cfg.window.pump_window_size,
        step_size=cfg.window.pump_step_size,)
    pump_windows = np.nan_to_num(pump_windows, nan=0.0, posinf=0.0, neginf=0.0)

    _train_one(
        pump_windows,
        save_path=str(cfg.output.model_dir / "lstm_autoencoder_pump.pth"),
        loss_plot_path=str(cfg.output.plot_dir / "training_loss_pump.png"),
        title="PUMP",
    )

    log_info("Training completed")

if __name__ == "__main__":
    train()