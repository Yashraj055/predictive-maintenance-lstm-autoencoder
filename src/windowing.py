import numpy as np

def _validate_window_params(window_size: int, step_size: int) -> None:
    if not isinstance(window_size, int) or not isinstance(step_size, int):
        raise TypeError("window_size and step_size must be integers")
    if window_size <= 0 or step_size <= 0:
        raise ValueError("window_size and step_size must be positive")
    if step_size > window_size:
        raise ValueError("step_size cannot be greater than window_size")

def _validate_array(data: np.ndarray) -> None:
    if data is None:
        raise ValueError("Input data is None")
    if not isinstance(data, np.ndarray):
        raise TypeError("Input data must be a numpy array")
    if data.size == 0:
        raise ValueError("Input data array is empty")

def window_1d_signal(signal: np.ndarray, window_size: int, step_size: int) -> np.ndarray:
    _validate_array(signal)
    _validate_window_params(window_size, step_size)

    if signal.ndim != 1:
        raise ValueError(f"Expected 1D signal, got shape {signal.shape}")

    total_length = signal.shape[0]
    if total_length < window_size:
        raise ValueError("Signal length is smaller than window_size")

    windows = []
    for start in range(0, total_length - window_size + 1, step_size):
        end = start + window_size
        w = signal[start:end]
        if w.shape[0] == window_size:
            windows.append(w)

    windows = np.array(windows, dtype=np.float32)
    if windows.size == 0:
        raise ValueError("No windows were created from 1D signal")

    return windows[..., np.newaxis]  # (num_windows, window_size, 1)

def window_2d_signal(data: np.ndarray, window_size: int, step_size: int) -> np.ndarray:
    _validate_array(data)
    _validate_window_params(window_size, step_size)

    if data.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {data.shape}")

    time_steps, num_features = data.shape
    if time_steps < window_size:
        raise ValueError("Data length is smaller than window_size")

    windows = []
    for start in range(0, time_steps - window_size + 1, step_size):
        end = start + window_size
        w = data[start:end, :]
        if w.shape == (window_size, num_features):
            windows.append(w)

    windows = np.array(windows, dtype=np.float32)
    if windows.size == 0:
        raise ValueError("No windows were created from 2D data")

    return windows

def create_windows(data: np.ndarray, window_size: int, step_size: int) -> np.ndarray:
    _validate_array(data)

    if data.ndim == 1:
        return window_1d_signal(data, window_size, step_size)

    if data.ndim == 2:
        return window_2d_signal(data, window_size, step_size)

    raise ValueError(f"Unsupported data dimensionality: {data.ndim}")