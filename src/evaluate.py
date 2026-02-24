import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from config import cfg
from data_loader import load_motor_data, load_pump_data
from preprocessing import normalize_data
from windowing import create_windows
from model_autoencoder import LSTMAutoencoder, get_device
from thresholds import compute_thresholds
from plot_utils import plot_anomaly_scores
from utils_logging import log_info

def _load_model(model_path: str, input_dim: int, seq_len: int) -> torch.nn.Module:
    device = get_device()

    model = LSTMAutoencoder(
        input_dim=input_dim,
        hidden_dim=cfg.model.lstm_units,
        latent_dim=cfg.model.latent_dim,
        seq_len=seq_len,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
    ).to(device)

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model

def _score_windows(model: torch.nn.Module, windows: np.ndarray, batch_size: int = 256) -> np.ndarray:
    device = get_device()
    criterion = nn.MSELoss(reduction="none")

    x = torch.tensor(windows, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x),
        batch_size=batch_size,
        shuffle=False
    )

    scores_list = []

    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            recon = model(batch)
            loss = criterion(recon, batch)
            batch_scores = loss.mean(dim=(1, 2)).detach().cpu().numpy()
            scores_list.append(batch_scores)

    return np.concatenate(scores_list, axis=0)

def evaluate() -> None:
    os.makedirs(cfg.output.plot_dir, exist_ok=True)

    # Motor
    log_info("Evaluating motor model")
    motor_signal = load_motor_data()
    motor_norm, _ = normalize_data(motor_signal)
    motor_norm = motor_norm.squeeze()

    motor_windows = create_windows(
        motor_norm,
        window_size=cfg.window.motor_window_size,
        step_size=cfg.window.motor_step_size,
    )

    motor_model_path = str(cfg.output.model_dir / "lstm_autoencoder_motor.pth")
    motor_model = _load_model(motor_model_path, motor_windows.shape[2], motor_windows.shape[1])
    motor_scores = _score_windows(motor_model, motor_windows,batch_size=4)
    motor_thr = compute_thresholds(motor_scores, percentile=95.0, k=3.0)

    motor_csv = str(cfg.output.plot_dir / "anomaly_scores_motor.csv")
    pd.DataFrame({
        "anomaly_score": motor_scores,
        "is_anomaly_p95": motor_scores > motor_thr.p95,
        "is_anomaly_mean_std": motor_scores > motor_thr.mean_plus_k_std,
    }).to_csv(motor_csv, index=False)

    plot_anomaly_scores(
        motor_scores,
        threshold=motor_thr.p95,
        save_path=str(cfg.output.plot_dir / "anomaly_scores_motor.png"),
    )

    log_info("Motor thresholds p95={:.6f} mean+3std={:.6f}", motor_thr.p95, motor_thr.mean_plus_k_std)

    import gc
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # Pump
    log_info("Evaluating pump model")
    pump_data = load_pump_data()
    pump_norm, _ = normalize_data(pump_data)

    pump_windows = create_windows(
        pump_norm,
        window_size=cfg.window.pump_window_size,
        step_size=cfg.window.pump_step_size,
    )

    pump_model_path = str(cfg.output.model_dir / "lstm_autoencoder_pump.pth")
    pump_model = _load_model(pump_model_path, pump_windows.shape[2], pump_windows.shape[1])
    pump_scores = _score_windows(pump_model, pump_windows)
    pump_thr = compute_thresholds(pump_scores, percentile=95.0, k=3.0)

    pump_csv = str(cfg.output.plot_dir / "anomaly_scores_pump.csv")
    pd.DataFrame({
        "anomaly_score": pump_scores,
        "is_anomaly_p95": pump_scores > pump_thr.p95,
        "is_anomaly_mean_std": pump_scores > pump_thr.mean_plus_k_std,
    }).to_csv(pump_csv, index=False)

    plot_anomaly_scores(
        pump_scores,
        threshold=pump_thr.p95,
        save_path=str(cfg.output.plot_dir / "anomaly_scores_pump.png"),
    )

    log_info("Pump thresholds p95={:.6f} mean+3std={:.6f}", pump_thr.p95, pump_thr.mean_plus_k_std)

    log_info("Evaluation completed. CSV and plots saved in outputs/plots")

if __name__ == "__main__":
    evaluate()