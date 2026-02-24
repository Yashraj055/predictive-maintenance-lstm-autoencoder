from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
import os

# Basic Data Cleaning

def remove_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
  
    if df.empty:
        raise ValueError("DataFrame is empty")

    nunique = df.nunique()
    constant_cols = nunique[nunique <= 1].index.tolist()
    if constant_cols:
        df = df.drop(columns=constant_cols)

    return df

def remove_non_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:

    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        raise ValueError("No numeric columns found")

    return numeric_df

def handle_missing_values(
    df: pd.DataFrame,
    method: str = "ffill"
) -> pd.DataFrame:
    if df.isnull().sum().sum() == 0:
        return df
    if method == "ffill":
        return df.ffill().bfill()
    if method == "bfill":
        return df.bfill().ffill()
    if method == "mean":
        return df.fillna(df.mean())
    raise ValueError(f"Unknown missing value method: {method}")

# Feature Selection

def drop_time_columns(
    df: pd.DataFrame,
    possible_time_cols: Optional[List[str]] = None
) -> pd.DataFrame:

    if possible_time_cols is None:
        possible_time_cols = [
            "time",
            "timestamp",
            "date",
            "datetime",
            "index"
        ]

    cols_to_drop = [
        col for col in df.columns
        if col.lower() in possible_time_cols
    ]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    return df

# Scaling/Normalization

def fit_scaler(
    data: np.ndarray,
    scaler_type: str = "standard"
):
    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaler type: {scaler_type}")

    scaler.fit(data)
    return scaler


def apply_scaler(
    data: np.ndarray,
    scaler
) -> np.ndarray:
 
    if scaler is None:
        raise ValueError("Scaler is None")

    scaled = scaler.transform(data)
    return scaled.astype(np.float32)


def save_scaler(
    scaler,
    save_path: str
) -> None:

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(scaler, save_path)


def load_scaler(
    load_path: str
):

    if not os.path.exists(load_path):
        raise FileNotFoundError(f"Scaler not found at {load_path}")

    return joblib.load(load_path)

# Window-Level Preprocessing

def flatten_windows(
    windows: np.ndarray
) -> np.ndarray:

    if windows.ndim != 3:
        raise ValueError(
            f"Expected 3D windows, got {windows.shape}"
        )

    num_windows, window_size, num_features = windows.shape

    flattened = windows.reshape(
        num_windows,
        window_size * num_features
    )

    return flattened.astype(np.float32)

def normalize_windows(
    windows: np.ndarray,
    scaler_type: str = "standard",
    scaler_save_path: Optional[str] = None
) -> Tuple[np.ndarray, object]:

    if windows.ndim != 3:
        raise ValueError("Windows must be 3D")

    num_windows, window_size, num_features = windows.shape

    reshaped = windows.reshape(
        -1,
        num_features
    )

    scaler = fit_scaler(
        reshaped,
        scaler_type=scaler_type
    )

    scaled = apply_scaler(
        reshaped,
        scaler
    )

    scaled_windows = scaled.reshape(
        num_windows,
        window_size,
        num_features
    )

    if scaler_save_path is not None:
        save_scaler(scaler, scaler_save_path)

    return scaled_windows, scaler

# Full Preprocessing Pipeline

def preprocess_dataframe(
    df: pd.DataFrame,
    missing_method: str = "ffill"
) -> pd.DataFrame:
  
    df = remove_non_numeric_columns(df)
    df = drop_time_columns(df)
    df = handle_missing_values(df, method=missing_method)
    df = remove_constant_columns(df)

    if df.empty:
        raise ValueError("DataFrame became empty after preprocessing")

    return df

def preprocess_numpy(
    data: np.ndarray,
    scaler_type: str = "standard",
    scaler_path: Optional[str] = None
) -> Tuple[np.ndarray, object]:

    if data.ndim == 1:
        data = data.reshape(-1, 1)

    scaler = fit_scaler(data, scaler_type)
    scaled = apply_scaler(data, scaler)

    if scaler_path:
        save_scaler(scaler, scaler_path)

    return scaled, scaler

def normalize_data(
    data: np.ndarray,
    scaler_type: str = "standard",
    scaler_path: Optional[str] = None
):
    scaled_data, scaler = preprocess_numpy(
        data=data,
        scaler_type=scaler_type,
        scaler_path=scaler_path
    )

    return scaled_data, scaler

# Debug/Standalone Test

if __name__ == "__main__":

    print("Running preprocessing sanity checks")

    # Fake sensor data
    df = pd.DataFrame({
        "sensor1": np.random.rand(1000),
        "sensor2": np.random.rand(1000),
        "constant": 1
    })

    df_clean = preprocess_dataframe(df)
    print("Cleaned DF shape:", df_clean.shape)

    data = df_clean.values
    scaled, scaler = preprocess_numpy(data)

    print("Scaled data shape:", scaled.shape)

    print("Preprocessing sanity checks passed.")