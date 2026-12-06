"""Time-gated Ridge residuals with a genuinely ball-free ablation interface."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from residual_model import FEATURE_NAMES, KEYS, FUTURE_KEYS, reconstruct_positions
from trajectory import constant_velocity_coordinates, velocity_components


BALL_FEATURES = {
    "ball_relative_x", "ball_relative_y", "ball_distance",
    "horizon_x_ball_relative_x", "horizon_x_ball_relative_y",
}
BASE_CONTEXT = [
    "origin_x", "origin_y", "s", "dir", "input_last_frame", "input_length",
    "num_frames_output", "player_role", "play_direction",
]


def feature_names(include_ball: bool) -> list[str]:
    return [name for name in FEATURE_NAMES if include_ball or name not in BALL_FEATURES]


def _finite(frame: pd.DataFrame, columns: list[str]) -> None:
    if not np.isfinite(frame[columns].to_numpy(dtype=np.float64)).all():
        raise ValueError(f"Non-finite values in {columns}")


def make_context(history: pd.DataFrame, include_ball: bool = True) -> pd.DataFrame:
    required = [*FUTURE_KEYS, "player_to_predict", "x", "y", "s", "dir",
                "num_frames_output", "player_role", "play_direction"]
    if include_ball:
        required += ["ball_land_x", "ball_land_y"]
    missing = set(required) - set(history.columns)
    if missing:
        raise ValueError(f"Missing historical input columns: {sorted(missing)}")
    # Select only permitted inputs; neither labels nor unused ball fields can enter this context.
    data = history[required].copy()
    if data.empty or data.isna().any().any() or data.duplicated(FUTURE_KEYS).any():
        raise ValueError("Empty histories, missing input values, or duplicate historical keys")
    numeric = [*FUTURE_KEYS, "x", "y", "s", "dir", "num_frames_output"]
    if include_ball:
        numeric += ["ball_land_x", "ball_land_y"]
    _finite(data, numeric)
    for column in FUTURE_KEYS + ["num_frames_output"]:
        values = data[column].to_numpy(dtype=float)
        if not np.equal(values, np.floor(values)).all():
            raise ValueError(f"Non-integer {column}")
    if (data.frame_id < 1).any() or (data.num_frames_output < 1).any() or (data.s < 0).any():
        raise ValueError("Negative speed or non-positive frame/horizon")
    if not data.dir.between(0, 360).all():
        raise ValueError("dir must use degrees in [0, 360]")
    if not data.player_to_predict.isin([True, False]).all():
        raise ValueError("player_to_predict must contain Boolean values")
    constants = ["player_to_predict", "num_frames_output", "player_role", "play_direction"]
    if include_ball:
        constants += ["ball_land_x", "ball_land_y"]
    if (data.groupby(KEYS)[constants].nunique(dropna=False) > 1).any().any():
        raise ValueError("Target eligibility or context changes within a player history")
    ordered = data.sort_values(FUTURE_KEYS, kind="stable")
    lengths = ordered.groupby(KEYS).frame_id.agg(["min", "max", "size"])
    if ((lengths["min"] != 1) | (lengths["max"] != lengths["size"])).any():
        raise ValueError("Historical frames must be consecutive and start at one")
    last = ordered.groupby(KEYS, sort=False).tail(1)
    context = last.loc[last.player_to_predict].copy()
    if context.empty:
        raise ValueError("No eligible target players")
    if not context.player_role.isin(["Targeted Receiver", "Defensive Coverage"]).all():
        raise ValueError("Unknown target role")
    if not context.play_direction.isin(["left", "right"]).all():
        raise ValueError("Unknown play direction")
    context = context.rename(columns={"x": "origin_x", "y": "origin_y", "frame_id": "input_last_frame"})
    context["input_length"] = context.input_last_frame
    columns = KEYS + BASE_CONTEXT + (["ball_land_x", "ball_land_y"] if include_ball else [])
    return context[columns].reset_index(drop=True)


def inference_rows(context: pd.DataFrame, targets: pd.DataFrame, include_ball: bool = True,
                   require_complete: bool = True) -> pd.DataFrame:
    """Join historical context to a label-free ordered list of future target keys."""
    if {"x", "y", "true_x", "true_y", "residual_x", "residual_y"} & set(targets.columns):
        raise ValueError("Pass target keys without future coordinates or labels")
    required = KEYS + BASE_CONTEXT + (["ball_land_x", "ball_land_y"] if include_ball else [])
    missing = (set(required) - set(context.columns)) | (set(FUTURE_KEYS) - set(targets.columns))
    if missing:
        raise ValueError(f"Missing inference columns: {sorted(missing)}")
    context = context[required].copy()
    if context.duplicated(KEYS).any() or targets.duplicated(FUTURE_KEYS).any() or targets.empty:
        raise ValueError("Duplicate context/target keys or empty targets")
    columns = FUTURE_KEYS + (["id"] if "id" in targets.columns else [])
    ordered = targets[columns].copy()
    _finite(ordered, FUTURE_KEYS)
    if not np.equal(ordered.frame_id, np.floor(ordered.frame_id)).all():
        raise ValueError("Future frame_id must be integer")
    ordered["_target_order"] = np.arange(len(ordered))
    rows = ordered.merge(context, on=KEYS, how="left", sort=False, validate="many_to_one", indicator=True)
    if (rows._merge != "both").any():
        raise ValueError("Future target has no eligible historical context")
    if (rows.frame_id < 1).any() or (rows.frame_id > rows.num_frames_output).any():
        raise ValueError("Future frame outside the supplied horizon")
    if require_complete:
        counts = rows.groupby(KEYS).frame_id.agg(["min", "max", "size"])
        horizons = rows.groupby(KEYS).num_frames_output.first()
        if ((counts["min"] != 1) | (counts["max"] != horizons) | (counts["size"] != horizons)).any():
            raise ValueError("Required target list does not cover complete horizons")
        if set(map(tuple, counts.index)) != set(map(tuple, context[KEYS].itertuples(index=False, name=None))):
            raise ValueError("An eligible target player is absent from the target list")
    rows = rows.sort_values("_target_order", kind="stable").drop(columns=["_target_order", "_merge"])
    rows["horizon_seconds"] = rows.frame_id.to_numpy(dtype=float) / 10.0
    rows["constant_velocity_x"], rows["constant_velocity_y"] = constant_velocity_coordinates(
        rows.origin_x, rows.origin_y, rows.s, rows.dir, rows.frame_id
    )
    return rows.reset_index(drop=True)


def features(rows: pd.DataFrame, include_ball: bool) -> np.ndarray:
    """Ball-free branch never accesses or computes any ball-dependent input."""
    t = rows.horizon_seconds.to_numpy(dtype=np.float64)
    if not np.isfinite(t).all() or (t < 0).any():
        raise ValueError("Prediction time must be finite and nonnegative")
    if not np.allclose(t, rows.frame_id.to_numpy(dtype=float) / 10., rtol=0, atol=1e-12):
        raise ValueError("Future frame_id and horizon_seconds use inconsistent timelines")
    vx, vy = velocity_components(rows.s, rows.dir)
    values = {
        "origin_x": rows.origin_x.to_numpy(dtype=float),
        "origin_y": rows.origin_y.to_numpy(dtype=float),
        "speed": rows.s.to_numpy(dtype=float),
        "velocity_x": vx, "velocity_y": vy,
        "horizon_seconds": t, "horizon_seconds_squared": t * t,
        "is_targeted_receiver": (rows.player_role == "Targeted Receiver").to_numpy(dtype=float),
        "is_left_play": (rows.play_direction == "left").to_numpy(dtype=float),
    }
    if not rows.player_role.isin(["Targeted Receiver", "Defensive Coverage"]).all():
        raise ValueError("Unknown target role")
    if not rows.play_direction.isin(["left", "right"]).all():
        raise ValueError("Unknown play direction")
    if include_ball:
        dx = rows.ball_land_x.to_numpy(dtype=float) - values["origin_x"]
        dy = rows.ball_land_y.to_numpy(dtype=float) - values["origin_y"]
        values.update({
            "ball_relative_x": dx, "ball_relative_y": dy, "ball_distance": np.hypot(dx, dy),
            "horizon_x_ball_relative_x": t * dx, "horizon_x_ball_relative_y": t * dy,
        })
    matrix = np.column_stack([values[name] for name in feature_names(include_ball)])
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite features")
    return matrix


class ZeroOriginRidge:
    """r_hat = t * (b + standardized(phi) @ W); fit the original residual SSE."""

    def __init__(self, include_ball: bool = True, alpha: float = 100.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.include_ball, self.alpha = bool(include_ball), float(alpha)
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.coef: np.ndarray | None = None

    def _design(self, rows: pd.DataFrame) -> np.ndarray:
        if self.mean is None or self.scale is None:
            raise RuntimeError("Model has not been fitted")
        standardized = (features(rows, self.include_ball) - self.mean) / self.scale
        # Scaling happens INSIDE the outer time multiplier. There is no free intercept outside it.
        return rows.horizon_seconds.to_numpy(dtype=float)[:, None] * np.column_stack(
            [np.ones(len(rows)), standardized]
        )

    def fit(self, rows: pd.DataFrame, residual_targets: np.ndarray) -> "ZeroOriginRidge":
        target = np.asarray(residual_targets, dtype=np.float64)
        if target.shape != (len(rows), 2) or not np.isfinite(target).all() or len(rows) == 0:
            raise ValueError("Expected finite true-minus-baseline targets with shape (N, 2)")
        if (rows.horizon_seconds <= 0).any():
            raise ValueError("Training rows must be at strictly positive future times")
        matrix = features(rows, self.include_ball)
        self.mean = matrix.mean(axis=0)
        sigma = matrix.std(axis=0)
        self.scale = np.where(sigma > 1e-12, sigma, 1.0)
        design = self._design(rows)
        penalty = np.eye(design.shape[1]) * self.alpha
        penalty[0, 0] = 0.0  # b multiplies t; it is not a free position intercept.
        self.coef = np.linalg.solve(design.T @ design + penalty, design.T @ target)
        if not np.isfinite(self.coef).all():
            raise ValueError("Fit produced non-finite coefficients")
        return self

    def predict_residual(self, rows: pd.DataFrame) -> np.ndarray:
        if self.coef is None:
            raise RuntimeError("Fit or load the model first")
        residual = self._design(rows) @ self.coef
        if not np.isfinite(residual).all():
            raise ValueError("Non-finite predicted residual")
        return residual

    def predict_positions(self, rows: pd.DataFrame) -> np.ndarray:
        x, y = constant_velocity_coordinates(rows.origin_x, rows.origin_y, rows.s, rows.dir, rows.frame_id)
        return reconstruct_positions(np.column_stack([x, y]), self.predict_residual(rows))

    def predict(self, history: pd.DataFrame, target_keys: pd.DataFrame) -> pd.DataFrame:
        rows = inference_rows(make_context(history, self.include_ball), target_keys, self.include_ball)
        position = self.predict_positions(rows)
        output = rows[FUTURE_KEYS + (["id"] if "id" in rows else [])].copy()
        output["x"], output["y"] = position[:, 0], position[:, 1]
        return output

    def save(self, path: Path) -> None:
        if self.coef is None:
            raise RuntimeError("Cannot save an unfitted model")
        np.savez_compressed(path, kind=np.asarray("zero_origin_ridge_v1"), alpha=self.alpha,
                            include_ball=np.asarray(self.include_ball), names=feature_names(self.include_ball),
                            mean=self.mean, scale=self.scale, coef=self.coef)

    @classmethod
    def load(cls, path: Path) -> "ZeroOriginRidge":
        with np.load(path, allow_pickle=False) as artifact:
            if str(artifact["kind"]) != "zero_origin_ridge_v1":
                raise ValueError("Wrong saved model kind")
            model = cls(bool(artifact["include_ball"]), float(artifact["alpha"]))
            if artifact["names"].tolist() != feature_names(model.include_ball):
                raise ValueError("Saved feature schema mismatch")
            model.mean, model.scale, model.coef = (artifact[k].copy() for k in ["mean", "scale", "coef"])
        n = len(feature_names(model.include_ball))
        if model.mean.shape != (n,) or model.scale.shape != (n,) or model.coef.shape != (n + 1, 2):
            raise ValueError("Saved model array shapes mismatch")
        if not all(np.isfinite(v).all() for v in [model.mean, model.scale, model.coef]) or (model.scale <= 0).any():
            raise ValueError("Invalid saved parameters")
        return model
