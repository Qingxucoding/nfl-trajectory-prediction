"""Frozen full Ridge basis with a sequence-normalized initial-velocity penalty."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from residual_model import KEYS
from zero_origin_model import ZeroOriginRidge, feature_names, features


NAMES = feature_names(True)


class SoftVelocityRidge(ZeroOriginRidge):
    """r_hat=t*[1,Z(phi(t))] beta, with soft regularization on r_hat'(0).

    Mean loss: ||Y-D beta||^2/N + alpha*||W||^2/N
               + strength*tau_seconds^2*||C beta||^2/M.
    The ordinary Ridge penalty excludes b; the velocity penalty acts on C beta,
    including b and every feature combination contributing at the origin.
    """

    def __init__(self, mean: np.ndarray, scale: np.ndarray, alpha: float = 100.,
                 strength: float = .1, tau_seconds: float = 1.):
        super().__init__(include_ball=True, alpha=alpha)
        self.mean = np.asarray(mean, dtype=np.float64).copy()
        self.scale = np.asarray(scale, dtype=np.float64).copy()
        self.strength = float(strength)
        self.tau_seconds = float(tau_seconds)
        if self.mean.shape != (14,) or self.scale.shape != (14,):
            raise ValueError("Expected the complete frozen 14-feature scaler")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("Invalid frozen scaler")
        if not np.isfinite(self.strength) or self.strength < 0:
            raise ValueError("strength must be finite and nonnegative")
        if not np.isfinite(self.tau_seconds) or self.tau_seconds <= 0:
            raise ValueError("tau_seconds must be finite and positive")
        self.fit_diagnostics: dict | None = None

    @classmethod
    def from_complete_model(cls, source: ZeroOriginRidge) -> "SoftVelocityRidge":
        if not source.include_ball or source.mean is None or source.scale is None:
            raise ValueError("Scaler source must be the fitted complete zero-origin model")
        return cls(source.mean, source.scale, alpha=100., strength=.1, tau_seconds=1.)

    def origin_design(self, endpoints: pd.DataFrame) -> np.ndarray:
        """One row per unique target-player sequence, independent of future horizon."""
        if endpoints.empty or endpoints.duplicated(KEYS).any():
            raise ValueError("Initial-velocity penalty requires unique nonempty player-sequence contexts")
        origin = endpoints.copy()
        # Zero RAW time variables before the unchanged train-only feature standardization.
        # features() recomputes t^2 and t*ball offsets from this raw t=0.
        origin["frame_id"], origin["horizon_seconds"] = 0, 0.
        return np.column_stack([np.ones(len(origin)), (features(origin, True) - self.mean) / self.scale])

    def initial_residual_velocity(self, endpoints: pd.DataFrame) -> np.ndarray:
        if self.coef is None:
            raise RuntimeError("Fit or load the model first")
        return self.origin_design(endpoints) @ self.coef

    def normal_terms(self, D: np.ndarray, Y: np.ndarray, C: np.ndarray) -> dict[str, np.ndarray | float]:
        """Assemble matrices only. No solve or parameter estimation is performed here."""
        D = np.asarray(D, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        C = np.asarray(C, dtype=np.float64)
        if D.ndim != 2 or D.shape[1] != 15 or len(D) == 0 or Y.shape != (len(D), 2):
            raise ValueError("Expected D=(N,15), Y=(N,2), N>0")
        if C.ndim != 2 or C.shape[1] != 15 or len(C) == 0:
            raise ValueError("Expected C=(M,15), M>0")
        if not all(np.isfinite(a).all() for a in [D, Y, C]):
            raise ValueError("Non-finite normal-equation inputs")
        ridge = np.eye(15) * self.alpha
        ridge[0, 0] = 0.
        multiplier = self.strength * self.tau_seconds ** 2 * len(D) / len(C)
        gram = D.T @ D
        velocity = multiplier * (C.T @ C)
        return {"data_gram": gram, "ridge_penalty": ridge, "velocity_penalty": velocity,
                "system": gram + ridge + velocity, "rhs": D.T @ Y,
                "velocity_sum_loss_multiplier": float(multiplier)}

    def objective_terms(self, D: np.ndarray, Y: np.ndarray, C: np.ndarray,
                        beta: np.ndarray) -> dict[str, float]:
        error = Y - D @ beta
        data = float(np.sum(error ** 2) / len(D))
        ridge = float(self.alpha * np.sum(beta[1:] ** 2) / len(D))
        initial_speed_sq = float(np.sum((C @ beta) ** 2) / len(C))
        soft = self.strength * self.tau_seconds ** 2 * initial_speed_sq
        return {"mean_vector_squared_error": data, "normalized_ordinary_ridge_penalty": ridge,
                "mean_endpoint_initial_speed_squared": initial_speed_sq,
                "normalized_soft_velocity_penalty": float(soft),
                "original_objective": data + ridge, "total_objective": data + ridge + soft}

    def fit_prepared(self, D: np.ndarray, Y: np.ndarray, C: np.ndarray) -> "SoftVelocityRidge":
        """One joint solve on matrices already frozen and audited by the runner."""
        if self.coef is not None:
            raise RuntimeError("This model has already been fitted")
        terms = self.normal_terms(D, Y, C)
        A, B = terms["system"], terms["rhs"]
        np.testing.assert_allclose(A, A.T, atol=1e-8, rtol=1e-13)
        np.linalg.cholesky(A)  # Verify SPD without estimating any model parameters.
        self.coef = np.linalg.solve(A, B)  # The sole project model fit.
        if not np.isfinite(self.coef).all():
            raise ValueError("Fitted coefficients are not finite")
        relative_residual = float(np.linalg.norm(A @ self.coef - B) / max(np.linalg.norm(B), 1.))
        if relative_residual > 1e-10:
            raise ArithmeticError("Normal-equation solve failed residual check")
        self.fit_diagnostics = {
            "D_shape": list(D.shape), "Y_shape": list(Y.shape), "C_shape": list(C.shape),
            "normal_equation_relative_residual": relative_residual,
            "penalized_system_condition_number": float(np.linalg.cond(A)),
            "min_eigenvalue": float(np.linalg.eigvalsh(A).min()),
            "velocity_sum_loss_multiplier": terms["velocity_sum_loss_multiplier"],
        }
        return self

    def fit(self, rows: pd.DataFrame, residual_targets: np.ndarray) -> "SoftVelocityRidge":
        raise RuntimeError("Use frozen, audited D/Y/C with fit_prepared; generic fit is disabled")

    def save(self, path: Path) -> None:
        if self.coef is None:
            raise RuntimeError("Cannot save an unfitted model")
        np.savez_compressed(path, kind=np.asarray("soft_initial_velocity_ridge_v1"), names=NAMES,
                            mean=self.mean, scale=self.scale, coef=self.coef, alpha=self.alpha,
                            strength=self.strength, tau_seconds=self.tau_seconds)

    @classmethod
    def load(cls, path: Path) -> "SoftVelocityRidge":
        with np.load(path, allow_pickle=False) as artifact:
            if str(artifact["kind"]) != "soft_initial_velocity_ridge_v1" or artifact["names"].tolist() != NAMES:
                raise ValueError("Saved model type or feature schema mismatch")
            model = cls(artifact["mean"], artifact["scale"], float(artifact["alpha"]),
                        float(artifact["strength"]), float(artifact["tau_seconds"]))
            model.coef = artifact["coef"].copy()
        if model.coef.shape != (15, 2) or not np.isfinite(model.coef).all():
            raise ValueError("Invalid saved coefficients")
        return model
