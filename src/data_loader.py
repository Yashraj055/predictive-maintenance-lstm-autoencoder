from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from preprocessing import preprocess_dataframe
from config import cfg
from utils_path import assert_exists
from utils_logging import log_info

def _check_file_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

def _check_not_empty(array: np.ndarray, name: str) -> None:
    if array is None or array.size == 0:
        raise ValueError(f"{name} is empty or None")

def _ensure_float32(array: np.ndarray) -> np.ndarray:
    if array.dtype != np.float32:
        return array.astype(np.float32)
    return array

def _pick_best_npz_signal(npz: np.lib.npyio.NpzFile) -> tuple[str, np.ndarray]:
    keys = list(npz.keys())
    if not keys:
        raise ValueError("NPZ contains no arrays.")

    best_key = None
    best_arr = None
    best_size = -1

    for k in keys:
        arr = npz[k]
        if isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.number):
            if arr.size > best_size:
                best_key = k
                best_arr = arr
                best_size = arr.size

    if best_key is None or best_arr is None:
        raise ValueError(f"No numeric arrays found in NPZ. Keys: {keys}")

    return best_key, best_arr

def load_motor_data() -> np.ndarray:
    motor_path: Path = cfg.data.motor_data_path
    assert_exists(motor_path)

    if motor_path.suffix.lower() != ".npz":
        raise ValueError(f"Motor file must be .npz, got: {motor_path}")

    npz = np.load(motor_path, allow_pickle=True)
    key, arr = _pick_best_npz_signal(npz)

    signal = np.asarray(arr).squeeze().ravel()
    _check_not_empty(signal, "Motor vibration signal")

    if signal.shape[0] < 1000:
        raise ValueError("Motor signal too short for meaningful analysis.")

    signal = _ensure_float32(signal)

    log_info("Motor data loaded from NPZ: {}", motor_path)
    log_info("Selected NPZ key: {}", key)
    log_info("Motor signal length: {}", signal.shape[0])

    return signal

def load_pump_data() -> np.ndarray:

    pump_path: Path = cfg.data.pump_data_path
    _check_file_exists(pump_path)
    df: pd.DataFrame = pd.read_csv(pump_path)
    if df.empty:
        raise ValueError("sensor.csv is empty")

    # Apply full preprocessing pipeline
    df = preprocess_dataframe(df)
    if df.isnull().values.any():
        raise ValueError("Pump data still contains NaN after preprocessing")
    data: np.ndarray = df.values.astype(np.float32)

    print(f"[INFO] Pump data loaded from CSV: {pump_path}")
    print(f"[INFO] Pump data shape: {data.shape}")
    print(f"[INFO] Pump sensors: {data.shape[1]}")

    return data

def load_all_data() -> Tuple[np.ndarray, np.ndarray]:
    return load_motor_data(), load_pump_data()

if __name__ == "__main__":
    log_info("Running data loader sanity check")
    m, p = load_all_data()
    log_info("Sanity check passed. Motor len={}, Pump shape={}", len(m), p.shape)