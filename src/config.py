from dataclasses import dataclass, field
from pathlib import Path

# PROJECT ROOT

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data Paths

@dataclass
class DataConfig:
    motor_data_path: Path = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "motor"
    / "motor_npz"
    / "CWRU_48k_load_1_CNN_data.npz"
    )
    pump_data_path: Path = PROJECT_ROOT / "data" / "raw" / "pump" / "sensor.csv"

# Windowing Configuration

@dataclass
class WindowConfig:
    # Motor vibration windowing
    motor_window_size: int = 2048
    motor_step_size: int = 512

    # Pump sensor windowing
    pump_window_size: int = 50
    pump_step_size: int = 10

# Model Configuration

@dataclass
class ModelConfig:
    latent_dim: int = 64
    lstm_units: int = 128
    dropout: float = 0.2
    num_layers: int = 2
    
# Training Configuration

@dataclass
class TrainingConfig:
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 0.001
    train_split: float = 0.7

# Output Paths

@dataclass
class OutputConfig:
    model_dir: Path = PROJECT_ROOT / "outputs" / "models"
    plot_dir: Path = PROJECT_ROOT / "outputs" / "plots"

# Master Config

@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

# Global config object
cfg = Config()