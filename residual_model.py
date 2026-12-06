from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trajectory import constant_velocity_coordinates, velocity_components


KEYS = ["game_id", "play_id", "nfl_id"]
FUTURE_KEYS = KEYS + ["frame_id"]
FEATURE_NAMES = [
    "origin_x",
    "origin_y",
    "speed",
    "velocity_x",
    "velocity_y",
    "horizon_seconds",
    "horizon_seconds_squared",
    "ball_relative_x",
    "ball_relative_y",
    "ball_distance",
    "horizon_x_ball_relative_x",
    "horizon_x_ball_relative_y",
    "is_targeted_receiver",
    "is_left_play",
]


def make_target_context(input_rows: pd.DataFrame) -> pd.DataFrame:
    required = KEYS + [
        "frame_id", "player_to_predict", "num_frames_output", "play_direction",
        "player_role", "x", "y", "s", "dir", "ball_land_x", "ball_land_y",
    ]
    missing = sorted(set(required).difference(input_rows.columns))
    if missing:
        raise ValueError(f"Input history is missing required columns: {missing}")
    if input_rows.duplicated(FUTURE_KEYS).any() or input_rows[required].isna().any().any():
        raise ValueError("Input history has duplicate keys or missing context values")

    grouped = input_rows.groupby(KEYS, sort=False)
    if (grouped["player_to_predict"].nunique(dropna=False) != 1).any():
        raise ValueError("player_to_predict changes within a player sequence")
    if (grouped["num_frames_output"].nunique(dropna=False) != 1).any():
        raise ValueError("num_frames_output changes within a player sequence")
    ordered = input_rows.sort_values(KEYS + ["frame_id"], kind="stable")
    summary = ordered.groupby(KEYS, sort=False).agg(
        input_first_frame=("frame_id", "min"),
        input_last_frame=("frame_id", "max"),
        input_length=("frame_id", "size"),
        input_unique_frames=("frame_id", "nunique"),
    )
    invalid = (
        (summary["input_first_frame"] != 1)
        | (summary["input_length"] != summary["input_unique_frames"])
        | (summary["input_last_frame"] != summary["input_unique_frames"])
    )
    if invalid.any():
        raise ValueError("Input histories must be contiguous, unique, and start at frame 1")

    last = ordered.groupby(KEYS, sort=False).tail(1)
    targets = last.loc[last["player_to_predict"]].copy()
    if not set(targets["player_role"].unique()).issubset({"Targeted Receiver", "Defensive Coverage"}):
        raise ValueError("Unexpected role among target players")
    if not set(targets["play_direction"].unique()).issubset({"left", "right"}):
        raise ValueError("Unexpected play_direction value")

    context = targets[
        KEYS + ["x", "y", "s", "dir", "frame_id", "num_frames_output", "play_direction",
                "player_role", "ball_land_x", "ball_land_y"]
    ].rename(columns={"x": "origin_x", "y": "origin_y", "frame_id": "input_last_frame"})
    context = context.join(summary["input_length"], on=KEYS).reset_index(drop=True)
    context_columns = [
        "origin_x", "origin_y", "s", "dir", "input_last_frame", "num_frames_output",
        "play_direction", "player_role", "ball_land_x", "ball_land_y", "input_length",
    ]
    if context.duplicated(KEYS).any() or context[context_columns].isna().any().any():
        raise ValueError("Target context is duplicated or incomplete")
    return context


def attach_target_rows(
    context: pd.DataFrame,
    target_rows: pd.DataFrame,
    require_complete_horizon: bool = True,
) -> pd.DataFrame:
    missing = sorted(set(FUTURE_KEYS).difference(target_rows.columns))
    if missing:
        raise ValueError(f"Future target rows are missing key columns: {missing}")
    if target_rows.duplicated(FUTURE_KEYS).any():
        raise ValueError("Future target rows contain duplicate keys")
    has_x, has_y = "x" in target_rows.columns, "y" in target_rows.columns
    if has_x != has_y:
        raise ValueError("Future labels must include both x and y or neither")
    if has_x and target_rows[["x", "y"]].isna().any().any():
        raise ValueError("Future labels contain missing coordinates")

    joined = target_rows.merge(context, on=KEYS, how="left", validate="many_to_one", indicator=True)
    if (joined["_merge"] != "both").any():
        raise ValueError(f"{int((joined['_merge'] != 'both').sum())} future rows have no target history")
    joined = joined.drop(columns="_merge")
    if (joined["frame_id"] < 1).any() or (joined["frame_id"] > joined["num_frames_output"]).any():
        raise ValueError("A future frame is outside its declared horizon")
    joined["horizon_seconds"] = joined["frame_id"].to_numpy(dtype=np.float64) / 10.0
    joined["constant_velocity_x"], joined["constant_velocity_y"] = constant_velocity_coordinates(
        joined["origin_x"], joined["origin_y"], joined["s"], joined["dir"], joined["frame_id"]
    )

    if has_x:
        joined = joined.rename(columns={"x": "true_x", "y": "true_y"})
        # Residual sign is fixed: observed future coordinate minus the baseline coordinate.
        joined["residual_x"] = joined["true_x"] - joined["constant_velocity_x"]
        joined["residual_y"] = joined["true_y"] - joined["constant_velocity_y"]
        reconstructed_x = joined["constant_velocity_x"] + joined["residual_x"]
        reconstructed_y = joined["constant_velocity_y"] + joined["residual_y"]
        if not np.allclose(reconstructed_x, joined["true_x"], rtol=0, atol=1e-12):
            raise AssertionError("X residual sign/reconstruction check failed")
        if not np.allclose(reconstructed_y, joined["true_y"], rtol=0, atol=1e-12):
            raise AssertionError("Y residual sign/reconstruction check failed")

    if require_complete_horizon:
        counts = joined.groupby(KEYS, sort=False)["frame_id"].agg(["min", "max", "size", "nunique"])
        horizons = joined.groupby(KEYS, sort=False)["num_frames_output"].agg(["first", "nunique"])
        invalid = (
            (counts["min"] != 1)
            | (counts["max"] != horizons["first"])
            | (counts["size"] != horizons["first"])
            | (counts["nunique"] != horizons["first"])
            | (horizons["nunique"] != 1)
        )
        if invalid.any():
            raise ValueError(f"{int(invalid.sum())} sequences do not cover their declared horizon")
    return joined.reset_index(drop=True)


def build_feature_matrix(rows: pd.DataFrame) -> np.ndarray:
    required = [
        "origin_x", "origin_y", "s", "dir", "horizon_seconds", "ball_land_x", "ball_land_y",
        "player_role", "play_direction",
    ]
    missing = sorted(set(required).difference(rows.columns))
    if missing:
        raise ValueError(f"Feature input is missing columns: {missing}")
    speed = rows["s"].to_numpy(dtype=np.float64)
    vx, vy = velocity_components(speed, rows["dir"].to_numpy(dtype=np.float64))
    horizon = rows["horizon_seconds"].to_numpy(dtype=np.float64)
    origin_x = rows["origin_x"].to_numpy(dtype=np.float64)
    origin_y = rows["origin_y"].to_numpy(dtype=np.float64)
    ball_dx = rows["ball_land_x"].to_numpy(dtype=np.float64) - origin_x
    ball_dy = rows["ball_land_y"].to_numpy(dtype=np.float64) - origin_y
    roles = rows["player_role"].astype(str)
    directions = rows["play_direction"].astype(str)
    if not set(roles.unique()).issubset({"Targeted Receiver", "Defensive Coverage"}):
        raise ValueError("Unexpected target-player role in features")
    if not set(directions.unique()).issubset({"left", "right"}):
        raise ValueError("Unexpected play_direction in features")
    features = np.column_stack(
        [
            origin_x,
            origin_y,
            speed,
            vx,
            vy,
            horizon,
            horizon * horizon,
            ball_dx,
            ball_dy,
            np.hypot(ball_dx, ball_dy),
            horizon * ball_dx,
            horizon * ball_dy,
            (roles == "Targeted Receiver").to_numpy(dtype=np.float64),
            (directions == "left").to_numpy(dtype=np.float64),
        ]
    )
    if features.shape[1] != len(FEATURE_NAMES) or not np.isfinite(features).all():
        raise ValueError("Feature matrix has an invalid shape or non-finite values")
    return features


def baseline_coordinates(rows: pd.DataFrame) -> np.ndarray:
    x, y = constant_velocity_coordinates(rows["origin_x"], rows["origin_y"], rows["s"], rows["dir"], rows["frame_id"])
    return np.column_stack([x, y])


def reconstruct_positions(baseline: np.ndarray, residual: np.ndarray) -> np.ndarray:
    baseline = np.asarray(baseline, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    if baseline.shape != residual.shape or baseline.ndim != 2 or baseline.shape[1] != 2:
        raise ValueError("Expected matching baseline/residual arrays with shape (n_rows, 2)")
    return baseline + residual


class StandardizedRidgeResidual:
    """CPU ridge regressor for x/y residuals with training-only feature scaling."""

    def __init__(self, alpha: float = 100.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = float(alpha)
        self.feature_mean: np.ndarray | None = None
        self.feature_scale: np.ndarray | None = None
        self.coefficients: np.ndarray | None = None

    def fit(self, rows: pd.DataFrame) -> "StandardizedRidgeResidual":
        if not {"residual_x", "residual_y"}.issubset(rows.columns):
            raise ValueError("Fit rows must contain true-minus-baseline residual labels")
        features = build_feature_matrix(rows)
        targets = rows[["residual_x", "residual_y"]].to_numpy(dtype=np.float64)
        if not np.isfinite(targets).all():
            raise ValueError("Residual labels contain non-finite values")
        self.feature_mean = features.mean(axis=0)
        scale = features.std(axis=0)
        self.feature_scale = np.where(scale > 1e-12, scale, 1.0)
        standardized = (features - self.feature_mean) / self.feature_scale
        design = np.column_stack([np.ones(len(standardized), dtype=np.float64), standardized])
        penalty = np.eye(design.shape[1], dtype=np.float64) * self.alpha
        penalty[0, 0] = 0.0
        self.coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
        if not np.isfinite(self.coefficients).all():
            raise ValueError("Ridge fit produced non-finite coefficients")
        return self

    def predict_residual(self, rows: pd.DataFrame) -> np.ndarray:
        if self.feature_mean is None or self.feature_scale is None or self.coefficients is None:
            raise RuntimeError("Fit or load the model before predicting")
        features = build_feature_matrix(rows)
        standardized = (features - self.feature_mean) / self.feature_scale
        design = np.column_stack([np.ones(len(standardized), dtype=np.float64), standardized])
        predictions = design @ self.coefficients
        if not np.isfinite(predictions).all():
            raise ValueError("Residual predictions contain non-finite values")
        return predictions

    def predict_positions(self, rows: pd.DataFrame) -> np.ndarray:
        return reconstruct_positions(baseline_coordinates(rows), self.predict_residual(rows))

    def save(self, path: Path) -> None:
        if self.feature_mean is None or self.feature_scale is None or self.coefficients is None:
            raise RuntimeError("Cannot save an unfitted model")
        np.savez_compressed(
            path,
            feature_names=np.asarray(FEATURE_NAMES, dtype="U64"),
            feature_mean=self.feature_mean,
            feature_scale=self.feature_scale,
            coefficients=self.coefficients,
            alpha=np.asarray([self.alpha], dtype=np.float64),
        )

    @classmethod
    def load(cls, path: Path) -> "StandardizedRidgeResidual":
        with np.load(path, allow_pickle=False) as artifact:
            if artifact["feature_names"].tolist() != FEATURE_NAMES:
                raise ValueError("Saved model feature schema does not match")
            model = cls(alpha=float(artifact["alpha"][0]))
            model.feature_mean = artifact["feature_mean"].copy()
            model.feature_scale = artifact["feature_scale"].copy()
            model.coefficients = artifact["coefficients"].copy()
        if model.coefficients.shape != (len(FEATURE_NAMES) + 1, 2):
            raise ValueError("Saved model coefficient shape is invalid")
        return model
