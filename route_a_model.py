"""Route A: unchanged features, first-order non-ball and second-order ball design."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from zero_origin_model import BALL_FEATURES, ZeroOriginRidge, feature_names, features


NAMES = feature_names(True)
BALL_MASK = np.asarray([name in BALL_FEATURES for name in NAMES], dtype=bool)
NONBALL_MASK = ~BALL_MASK


class RouteARidge(ZeroOriginRidge):
    """r = t*(b + Z_nonball W_nonball) + t**2*Z_ball W_ball.

    Uses the frozen complete zero-origin model's train-only feature scaler.
    Inherits the same raw-history / label-free target-key prediction interface.
    """

    def __init__(self, mean: np.ndarray, scale: np.ndarray, alpha: float = 100.0):
        super().__init__(include_ball=True, alpha=alpha)
        self.mean = np.asarray(mean, dtype=np.float64).copy()
        self.scale = np.asarray(scale, dtype=np.float64).copy()
        if self.mean.shape != (14,) or self.scale.shape != (14,):
            raise ValueError("Route A requires the original complete 14-feature scaler")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("Invalid frozen feature scaler")
        if BALL_MASK.sum() != 5 or NONBALL_MASK.sum() != 9:
            raise AssertionError("Wrong feature grouping")

    @classmethod
    def from_zero_origin(cls, source: ZeroOriginRidge) -> "RouteARidge":
        if not source.include_ball or source.mean is None or source.scale is None:
            raise ValueError("Scaler source must be the fitted complete zero-origin model")
        return cls(source.mean, source.scale, alpha=100.0)

    def _design(self, rows: pd.DataFrame) -> np.ndarray:
        standardized = (features(rows, True) - self.mean) / self.scale
        t = rows.horizon_seconds.to_numpy(dtype=np.float64)
        multipliers = np.broadcast_to(t[:, None], standardized.shape).copy()
        multipliers[:, BALL_MASK] = (t * t)[:, None]
        # Keep the original feature order. Do not center or rescale this design matrix.
        return np.column_stack([t, standardized * multipliers])

    def fit(self, rows: pd.DataFrame, residual_targets: np.ndarray) -> "RouteARidge":
        target = np.asarray(residual_targets, dtype=np.float64)
        if len(rows) == 0 or target.shape != (len(rows), 2) or not np.isfinite(target).all():
            raise ValueError("Expected finite true-minus-CV targets of shape (N, 2)")
        if (rows.horizon_seconds <= 0).any():
            raise ValueError("Training time must be strictly positive")
        matrix = features(rows, True)
        expected_scale = matrix.std(axis=0)
        expected_scale = np.where(expected_scale > 1e-12, expected_scale, 1.)
        # Verify provenance, but NEVER replace the saved scaling parameters.
        np.testing.assert_allclose(self.mean, matrix.mean(axis=0), rtol=0, atol=1e-12)
        np.testing.assert_allclose(self.scale, expected_scale, rtol=0, atol=1e-12)
        design = self._design(rows)
        penalty = np.eye(15, dtype=np.float64) * self.alpha
        penalty[0, 0] = 0.  # b is the unpenalized coefficient of t, not a free position intercept.
        self.coef = np.linalg.solve(design.T @ design + penalty, design.T @ target)
        if not np.isfinite(self.coef).all():
            raise ValueError("Non-finite fitted coefficients")
        return self

    def predict_components(self, rows: pd.DataFrame) -> dict[str, np.ndarray]:
        if self.coef is None:
            raise RuntimeError("Fit or load model first")
        design = self._design(rows)
        nonball_columns = np.r_[True, NONBALL_MASK]
        ball_columns = np.r_[False, BALL_MASK]
        return {
            "nonball": design[:, nonball_columns] @ self.coef[nonball_columns],
            "ball": design[:, ball_columns] @ self.coef[ball_columns],
        }

    def initial_residual_velocity(self, endpoint_rows: pd.DataFrame) -> np.ndarray:
        """Analytic derivative at zero, treating historical context as fixed."""
        at_zero = endpoint_rows.copy()
        at_zero["frame_id"], at_zero["horizon_seconds"] = 0, 0.
        z = (features(at_zero, True) - self.mean) / self.scale
        return self.coef[0] + z[:, NONBALL_MASK] @ self.coef[1:][NONBALL_MASK]

    def save(self, path: Path) -> None:
        if self.coef is None:
            raise RuntimeError("Cannot save an unfitted model")
        np.savez_compressed(
            path, kind=np.asarray("route_a_ridge_v1"), names=NAMES,
            ball_mask=BALL_MASK, mean=self.mean, scale=self.scale, coef=self.coef,
            alpha=np.asarray(self.alpha),
        )

    @classmethod
    def load(cls, path: Path) -> "RouteARidge":
        with np.load(path, allow_pickle=False) as artifact:
            if str(artifact["kind"]) != "route_a_ridge_v1":
                raise ValueError("Wrong model kind")
            if artifact["names"].tolist() != NAMES or not np.array_equal(artifact["ball_mask"], BALL_MASK):
                raise ValueError("Saved feature schema/group mismatch")
            model = cls(artifact["mean"], artifact["scale"], float(artifact["alpha"]))
            model.coef = artifact["coef"].copy()
        if model.coef.shape != (15, 2) or not np.isfinite(model.coef).all():
            raise ValueError("Invalid saved coefficient array")
        return model
