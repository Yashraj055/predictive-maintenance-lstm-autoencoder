import numpy as np
from dataclasses import dataclass

@dataclass
class ThresholdResult:
    p95: float
    mean_plus_k_std: float

def percentile_threshold(scores: np.ndarray, percentile: float = 95.0) -> float:
    if scores is None or scores.size == 0:
        raise ValueError("Scores array is empty")
    return float(np.percentile(scores, percentile))

def mean_std_threshold(scores: np.ndarray, k: float = 3.0) -> float:
    if scores is None or scores.size == 0:
        raise ValueError("Scores array is empty")
    return float(scores.mean() + k * scores.std())

def compute_thresholds(scores: np.ndarray, percentile: float = 95.0, k: float = 3.0) -> ThresholdResult:
    return ThresholdResult(
        p95=percentile_threshold(scores, percentile),
        mean_plus_k_std=mean_std_threshold(scores, k),
    )
