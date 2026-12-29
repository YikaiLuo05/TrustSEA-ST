"""Gene-wise conformal calibration for virtual ST predictions."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class GeneWiseConformalModel:
    alpha: float
    q: np.ndarray

    @property
    def target_coverage(self) -> float:
        return 1.0 - float(self.alpha)

    @property
    def interval_width(self) -> np.ndarray:
        return 2.0 * self.q

    @property
    def gene_confidence(self) -> np.ndarray:
        return 1.0 / (self.interval_width + 1e-8)


def _as_2d_float(name: str, value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array [spots, genes], got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or inf values.")
    return arr


def _validate_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    return alpha


def _conformal_quantile(scores: np.ndarray, alpha: float) -> np.ndarray:
    """Conservative split-conformal quantile along axis 0."""
    n = scores.shape[0]
    if n <= 0:
        raise ValueError("Calibration set must contain at least one spot.")
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    sorted_scores = np.sort(scores, axis=0)
    return sorted_scores[rank - 1]


def fit_gene_wise_conformal(
    calib_pred: np.ndarray,
    calib_gt: np.ndarray,
    alpha: float = 0.1,
) -> GeneWiseConformalModel:
    """Fit gene-wise conformal thresholds from calibration predictions."""
    alpha = _validate_alpha(alpha)
    pred = _as_2d_float("calib_pred", calib_pred)
    gt = _as_2d_float("calib_gt", calib_gt)
    if pred.shape != gt.shape:
        raise ValueError(f"calib_pred shape {pred.shape} != calib_gt shape {gt.shape}.")
    residual = np.abs(gt - pred)
    q = _conformal_quantile(residual, alpha=alpha)
    return GeneWiseConformalModel(alpha=alpha, q=q.astype(np.float64, copy=False))


def predict_gene_wise_intervals(
    test_pred: np.ndarray,
    model: GeneWiseConformalModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return lower, upper, and gene-wise interval width for test predictions."""
    pred = _as_2d_float("test_pred", test_pred)
    if pred.shape[1] != model.q.shape[0]:
        raise ValueError(
            f"test_pred has {pred.shape[1]} genes but conformal model has {model.q.shape[0]}."
        )
    lower = pred - model.q.reshape(1, -1)
    upper = pred + model.q.reshape(1, -1)
    return lower, upper, model.interval_width
