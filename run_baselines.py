from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from trajectory import constant_velocity_coordinates, velocity_components


SEED = 2026
FPS = 10.0
SPLIT_COUNTS = {"dev_train": 190, "dev_validation": 41, "final_holdout": 41}
KEYS = ["game_id", "play_id", "nfl_id"]
FUTURE_KEYS = KEYS + ["frame_id"]
INPUT_COLUMNS = [
    "game_id",
    "play_id",
    "player_to_predict",
    "nfl_id",
    "frame_id",
    "play_direction",
    "player_role",
    "x",
    "y",
    "s",
    "dir",
    "num_frames_output",
    "ball_land_x",
    "ball_land_y",
]
OUTPUT_COLUMNS = FUTURE_KEYS + ["x", "y"]
GROUP_COLUMNS = ["game_id", "play_id", "nfl_id", "frame_id", "player_role", "play_direction"]


def project_data_dir() -> Path:
    return Path(__file__).resolve().parent / "data"


def sha256_game_ids(game_ids: Iterable[int]) -> str:
    payload = "\n".join(str(int(value)) for value in sorted(game_ids)) + "\n"
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def make_split(data_dir: Path) -> tuple[pd.DataFrame, dict[str, list[int]]]:
    week_game_ids: dict[int, set[int]] = {}
    all_game_ids: set[int] = set()
    for week in range(1, 19):
        path = data_dir / "train" / f"input_2023_w{week:02d}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        ids = pd.read_csv(path, usecols=["game_id"])["game_id"].drop_duplicates()
        week_game_ids[week] = set(ids.astype("int64").tolist())
        overlap = all_game_ids.intersection(week_game_ids[week])
        if overlap:
            raise ValueError(f"Games occur in multiple week files: {sorted(overlap)[:5]}")
        all_game_ids.update(week_game_ids[week])

    sorted_ids = np.asarray(sorted(all_game_ids), dtype=np.int64)
    expected_total = sum(SPLIT_COUNTS.values())
    if len(sorted_ids) != expected_total:
        raise ValueError(f"Expected {expected_total} games, found {len(sorted_ids)}")

    rng = np.random.Generator(np.random.PCG64(SEED))
    permuted = rng.permutation(sorted_ids)
    permutation_order = {int(game_id): order for order, game_id in enumerate(permuted)}
    train_end = SPLIT_COUNTS["dev_train"]
    validation_end = train_end + SPLIT_COUNTS["dev_validation"]
    split_ids = {
        "dev_train": permuted[:train_end].tolist(),
        "dev_validation": permuted[train_end:validation_end].tolist(),
        "final_holdout": permuted[validation_end:].tolist(),
    }
    if any(len(ids) != SPLIT_COUNTS[name] for name, ids in split_ids.items()):
        raise AssertionError("Unexpected split sizes")
    sets = {name: set(ids) for name, ids in split_ids.items()}
    for left, right in (("dev_train", "dev_validation"), ("dev_train", "final_holdout"), ("dev_validation", "final_holdout")):
        if sets[left].intersection(sets[right]):
            raise AssertionError(f"Split overlap: {left} and {right}")

    manifest = pd.DataFrame(
        [
            {
                "game_id": int(game_id),
                "split": split,
                "permutation_order": permutation_order[int(game_id)],
                "seed": SEED,
            }
            for split, ids in split_ids.items()
            for game_id in ids
        ]
    )
    return manifest, split_ids


def read_game_chunks(path: Path, columns: list[str], game_ids: set[int], chunksize: int = 100_000) -> pd.DataFrame:
    selected = []
    for chunk in pd.read_csv(path, usecols=columns, chunksize=chunksize):
        match = chunk["game_id"].isin(game_ids)
        if match.any():
            selected.append(chunk.loc[match].copy())
    if not selected:
        return pd.DataFrame(columns=columns)
    return pd.concat(selected, ignore_index=True)


def load_validation_inputs(data_dir: Path, game_ids: set[int]) -> pd.DataFrame:
    pieces = []
    for week in range(1, 19):
        path = data_dir / "train" / f"input_2023_w{week:02d}.csv"
        pieces.append(read_game_chunks(path, INPUT_COLUMNS, game_ids))
    frame = pd.concat(pieces, ignore_index=True)
    if frame.empty:
        raise ValueError("No validation inputs were loaded")
    return frame


def load_validation_outputs(data_dir: Path, game_ids: set[int]) -> pd.DataFrame:
    pieces = []
    for week in range(1, 19):
        path = data_dir / "train" / f"output_2023_w{week:02d}.csv"
        pieces.append(read_game_chunks(path, OUTPUT_COLUMNS, game_ids))
    frame = pd.concat(pieces, ignore_index=True)
    if frame.empty:
        raise ValueError("No validation labels were loaded")
    return frame


def metric_bundle(frame: pd.DataFrame, dx_col: str, dy_col: str) -> dict[str, float | int]:
    dx = frame[dx_col].to_numpy(dtype=np.float64)
    dy = frame[dy_col].to_numpy(dtype=np.float64)
    n = len(frame)
    if n == 0:
        return {"rows": 0}
    squared_radius = dx * dx + dy * dy
    pooled = float(np.sqrt(squared_radius.sum() / (2.0 * n)))
    coordinate_mean = float(np.sqrt(np.mean(squared_radius / 2.0)))
    if not np.isclose(pooled, coordinate_mean, rtol=1e-12, atol=1e-12):
        raise AssertionError("Pooled RMSE formula check failed")
    return {
        "rows": int(n),
        "coordinate_rmse_yards": pooled,
        "x_rmse_yards": float(np.sqrt(np.mean(dx * dx))),
        "y_rmse_yards": float(np.sqrt(np.mean(dy * dy))),
        "mean_euclidean_error_yards": float(np.mean(np.sqrt(squared_radius))),
        "median_euclidean_error_yards": float(np.median(np.sqrt(squared_radius))),
    }


def direction_audit(inputs: pd.DataFrame) -> dict[str, object]:
    ordered = inputs.sort_values(KEYS + ["frame_id"], kind="stable").copy()
    grouped = ordered.groupby(KEYS, sort=False)
    previous_x = grouped["x"].shift(1)
    previous_y = grouped["y"].shift(1)
    previous_frame = grouped["frame_id"].shift(1)
    valid = (
        (ordered["frame_id"].to_numpy() - previous_frame.to_numpy() == 1)
        & ordered["s"].between(1.0, 10.0).to_numpy()
        & ordered["dir"].between(0.0, 360.0).to_numpy()
    )
    vx_observed = (ordered["x"].to_numpy(dtype=np.float64) - previous_x.to_numpy(dtype=np.float64)) * FPS
    vy_observed = (ordered["y"].to_numpy(dtype=np.float64) - previous_y.to_numpy(dtype=np.float64)) * FPS
    theta = np.deg2rad(ordered["dir"].to_numpy(dtype=np.float64))
    speed = ordered["s"].to_numpy(dtype=np.float64)
    vx_expected, vy_expected = velocity_components(speed, ordered["dir"].to_numpy(dtype=np.float64))
    error_sin_cos = np.hypot(vx_observed - vx_expected, vy_observed - vy_expected)
    error_cos_sin = np.hypot(vx_observed - speed * np.cos(theta), vy_observed - speed * np.sin(theta))
    valid &= np.isfinite(error_sin_cos) & np.isfinite(error_cos_sin)
    if not valid.any():
        raise ValueError("No valid history-frame pairs for direction audit")

    def summarize(mask: np.ndarray) -> dict[str, float | int]:
        left = error_sin_cos[mask]
        right = error_cos_sin[mask]
        return {
            "pairs": int(mask.sum()),
            "sin_cos_median_velocity_error": float(np.median(left)),
            "sin_cos_p95_velocity_error": float(np.quantile(left, 0.95)),
            "cos_sin_median_velocity_error": float(np.median(right)),
            "cos_sin_p95_velocity_error": float(np.quantile(right, 0.95)),
            "sin_cos_error_smaller_fraction": float(np.mean(left < right)),
        }

    by_direction: dict[str, object] = {}
    directions = ordered["play_direction"].astype(str).to_numpy()
    for direction in sorted(set(directions[valid])):
        by_direction[direction] = summarize(valid & (directions == direction))
    return {
        "method": "Consecutive validation input positions only; backward displacement divided by 0.1 s; current-frame s/dir; 1 <= s <= 10 yd/s; no labels used.",
        "all": summarize(valid),
        "by_play_direction": by_direction,
    }


def grouped_metrics(frame: pd.DataFrame, columns: list[str], baseline: str) -> pd.DataFrame:
    rows = []
    for key, group in frame.groupby(columns, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(columns, key))
        row.update(metric_bundle(group, f"{baseline}_error_x", f"{baseline}_error_y"))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Option B CPU kinematic baselines on a fixed game split.")
    parser.add_argument("--data-dir", type=Path, default=project_data_dir())
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest, split_ids = make_split(data_dir)
    manifest_path = output_dir / "split_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    validation_ids = set(split_ids["dev_validation"])
    train_ids = set(split_ids["dev_train"])

    # Only dev-validation rows are retained from input and target files.
    validation_inputs = load_validation_inputs(data_dir, validation_ids)
    validation_outputs = load_validation_outputs(data_dir, validation_ids)
    if validation_inputs["game_id"].isin(train_ids).any() or validation_outputs["game_id"].isin(train_ids).any():
        raise AssertionError("Development training game leaked into validation")
    if not set(validation_inputs["game_id"].unique()).issubset(validation_ids):
        raise AssertionError("Non-validation input rows were retained")
    if not set(validation_outputs["game_id"].unique()).issubset(validation_ids):
        raise AssertionError("Non-validation labels were retained")
    if validation_inputs.duplicated(FUTURE_KEYS).any() or validation_outputs.duplicated(FUTURE_KEYS).any():
        raise AssertionError("Duplicate input or target keys found")
    if validation_inputs[INPUT_COLUMNS].isna().any().any() or validation_outputs[OUTPUT_COLUMNS].isna().any().any():
        raise ValueError("Missing values in validation inputs or labels")

    sequence_group = validation_inputs.groupby(KEYS, sort=False)
    first_flags = sequence_group["player_to_predict"].nunique(dropna=False)
    first_horizons = sequence_group["num_frames_output"].nunique(dropna=False)
    if (first_flags != 1).any() or (first_horizons != 1).any():
        raise AssertionError("Prediction flag or horizon changes within an input sequence")
    sorted_inputs = validation_inputs.sort_values(KEYS + ["frame_id"], kind="stable")
    sequence_summary = sorted_inputs.groupby(KEYS, sort=False).agg(
        input_first_frame=("frame_id", "min"),
        input_last_frame=("frame_id", "max"),
        input_length=("frame_id", "size"),
        input_unique_frames=("frame_id", "nunique"),
    )
    if (
        (sequence_summary["input_first_frame"] != 1)
        | (sequence_summary["input_length"] != sequence_summary["input_unique_frames"])
        | (sequence_summary["input_last_frame"] != sequence_summary["input_unique_frames"])
    ).any():
        raise AssertionError("Non-contiguous or duplicate history frames found")

    last_rows = sorted_inputs.groupby(KEYS, sort=False).tail(1).copy()
    targets = last_rows.loc[last_rows["player_to_predict"]].copy()
    target_context = targets[
        KEYS
        + [
            "x",
            "y",
            "s",
            "dir",
            "frame_id",
            "num_frames_output",
            "play_direction",
            "player_role",
            "ball_land_x",
            "ball_land_y",
        ]
    ].rename(columns={"x": "origin_x", "y": "origin_y", "frame_id": "input_last_frame"})
    target_context = target_context.join(sequence_summary["input_length"], on=KEYS)
    validation_outputs = validation_outputs.merge(target_context, on=KEYS, how="left", validate="many_to_one", indicator=True)
    if (validation_outputs["_merge"] != "both").any():
        unmatched = int((validation_outputs["_merge"] != "both").sum())
        raise AssertionError(f"{unmatched} validation target rows have no target-player history")
    validation_outputs = validation_outputs.drop(columns="_merge")
    required_context = [
        "input_last_frame",
        "input_length",
        "num_frames_output",
        "origin_x",
        "origin_y",
        "s",
        "dir",
        "player_role",
        "play_direction",
    ]
    if validation_outputs[required_context].isna().any().any():
        raise AssertionError("Target history join produced missing context")
    if (validation_outputs["frame_id"] < 1).any() or (
        validation_outputs["frame_id"] > validation_outputs["num_frames_output"]
    ).any():
        raise AssertionError("Future target frame lies outside its declared horizon")

    target_counts = validation_outputs.groupby(KEYS, sort=False).agg(
        target_min_frame=("frame_id", "min"),
        target_max_frame=("frame_id", "max"),
        target_rows=("frame_id", "size"),
        target_unique_frames=("frame_id", "nunique"),
        expected_horizon=("num_frames_output", "first"),
        horizon_values=("num_frames_output", "nunique"),
    )
    bad_targets = (
        (target_counts["target_min_frame"] != 1)
        | (target_counts["target_max_frame"] != target_counts["expected_horizon"])
        | (target_counts["target_rows"] != target_counts["expected_horizon"])
        | (target_counts["target_unique_frames"] != target_counts["expected_horizon"])
        | (target_counts["horizon_values"] != 1)
    )
    if bad_targets.any():
        raise AssertionError(f"{int(bad_targets.sum())} target sequences do not match the declared horizon")
    if len(validation_outputs) != int(target_context["num_frames_output"].sum()):
        raise AssertionError("Scored target row count does not equal the sum of target horizons")

    # The angle audit uses validation history inputs only; future labels are not involved.
    audit = direction_audit(validation_inputs)
    future_seconds = validation_outputs["frame_id"].to_numpy(dtype=np.float64) / FPS
    validation_outputs["horizon_seconds"] = future_seconds
    validation_outputs["position_hold_x"] = validation_outputs["origin_x"].to_numpy(dtype=np.float64)
    validation_outputs["position_hold_y"] = validation_outputs["origin_y"].to_numpy(dtype=np.float64)
    validation_outputs["constant_velocity_x"], validation_outputs["constant_velocity_y"] = constant_velocity_coordinates(
        validation_outputs["origin_x"],
        validation_outputs["origin_y"],
        validation_outputs["s"],
        validation_outputs["dir"],
        validation_outputs["frame_id"],
    )
    for name in ("position_hold", "constant_velocity"):
        validation_outputs[f"{name}_error_x"] = validation_outputs[f"{name}_x"] - validation_outputs["x"]
        validation_outputs[f"{name}_error_y"] = validation_outputs[f"{name}_y"] - validation_outputs["y"]
    finite_prediction_columns = [
        "position_hold_x",
        "position_hold_y",
        "constant_velocity_x",
        "constant_velocity_y",
        "position_hold_error_x",
        "position_hold_error_y",
        "constant_velocity_error_x",
        "constant_velocity_error_y",
    ]
    if not np.isfinite(validation_outputs[finite_prediction_columns].to_numpy(dtype=np.float64)).all():
        raise AssertionError("Non-finite baseline predictions or errors")

    def outside_field_summary(x_col: str, y_col: str) -> dict[str, int | float]:
        x_values = validation_outputs[x_col].to_numpy(dtype=np.float64)
        y_values = validation_outputs[y_col].to_numpy(dtype=np.float64)
        x_out = (x_values < 0) | (x_values > 120)
        y_out = (y_values < 0) | (y_values > 160.0 / 3.0)
        return {
            "rows_outside_field": int((x_out | y_out).sum()),
            "x_values_outside_0_120": int(x_out.sum()),
            "y_values_outside_0_53p333": int(y_out.sum()),
            "max_x_beyond_boundary_yards": float(max(0.0, -x_values.min(), x_values.max() - 120.0)),
            "max_y_beyond_boundary_yards": float(max(0.0, -y_values.min(), y_values.max() - 160.0 / 3.0)),
        }

    metrics = {
        "split": {
            "method": "sorted unique game_id, NumPy Generator(PCG64(2026)), permutation slices 190/41/41",
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "total_games": len(manifest),
            "dev_train_games": len(split_ids["dev_train"]),
            "dev_validation_games": len(split_ids["dev_validation"]),
            "final_holdout_games": len(split_ids["final_holdout"]),
            "validation_game_ids_sha256": sha256_game_ids(split_ids["dev_validation"]),
            "final_holdout_labels_read_for_scoring": False,
        },
        "validation": {
            "games": int(validation_outputs["game_id"].nunique()),
            "plays": int(validation_outputs[["game_id", "play_id"]].drop_duplicates().shape[0]),
            "target_player_sequences": int(len(target_context)),
            "target_rows": int(len(validation_outputs)),
            "input_rows": int(len(validation_inputs)),
            "input_player_sequences": int(len(sequence_summary)),
            "direction_audit": audit,
            "integrity": {
                "game_overlap_with_dev_train": 0,
                "game_overlap_with_final_holdout": 0,
                "duplicate_input_keys": 0,
                "duplicate_target_keys": 0,
                "unmatched_target_rows": 0,
                "bad_history_sequences": 0,
                "bad_target_horizons": 0,
                "all_scored_target_players_flagged_true": True,
                "all_predictions_finite": True,
            },
            "boundary_checks": {
                "zero_speed_target_sequences": int((targets["s"] == 0).sum()),
                "ball_landing_plays_outside_120_by_53_33_yard_field": int(
                    targets[["game_id", "play_id", "ball_land_x", "ball_land_y"]]
                    .drop_duplicates(["game_id", "play_id"])
                    .eval("(ball_land_x < 0) | (ball_land_x > 120) | (ball_land_y < 0) | (ball_land_y > 53.333333333333336)")
                    .sum()
                ),
                "future_label_rows_outside_120_by_53_33_yard_field": int(
                    (
                        (validation_outputs["x"] < 0)
                        | (validation_outputs["x"] > 120)
                        | (validation_outputs["y"] < 0)
                        | (validation_outputs["y"] > 160.0 / 3.0)
                    ).sum()
                ),
                "position_hold_predictions_outside_120_by_53_33_yard_field": outside_field_summary(
                    "position_hold_x", "position_hold_y"
                ),
                "constant_velocity_predictions_outside_120_by_53_33_yard_field": outside_field_summary(
                    "constant_velocity_x", "constant_velocity_y"
                ),
                "prediction_rows_clipped": 0,
                "horizon_gt_48_target_sequences": int((target_context["num_frames_output"] > 48).sum()),
            },
        },
        "baselines": {
            "position_hold": metric_bundle(validation_outputs, "position_hold_error_x", "position_hold_error_y"),
            "constant_velocity": metric_bundle(validation_outputs, "constant_velocity_error_x", "constant_velocity_error_y"),
        },
    }

    ranked_horizons = validation_outputs["frame_id"].astype(int)
    validation_outputs["horizon_bin"] = pd.cut(
        ranked_horizons,
        bins=[0, 5, 10, 20, 40, np.inf],
        labels=["01-05", "06-10", "11-20", "21-40", "41+"],
    ).astype(str)
    train_player_ids = set()
    for week in range(1, 19):
        path = data_dir / "train" / f"input_2023_w{week:02d}.csv"
        # Read only player IDs from development-training games; no training labels are read.
        chunk_ids = read_game_chunks(path, ["game_id", "nfl_id"], train_ids, chunksize=200_000)
        train_player_ids.update(chunk_ids["nfl_id"].astype("int64").unique().tolist())
    validation_outputs["player_seen_in_dev_train"] = validation_outputs["nfl_id"].isin(train_player_ids)

    diagnostics = {
        "by_horizon": grouped_metrics(validation_outputs, ["horizon_bin"], "position_hold").merge(
            grouped_metrics(validation_outputs, ["horizon_bin"], "constant_velocity"),
            on=["horizon_bin", "rows"],
            suffixes=("_position_hold", "_constant_velocity"),
        ),
        "by_role": grouped_metrics(validation_outputs, ["player_role"], "position_hold").merge(
            grouped_metrics(validation_outputs, ["player_role"], "constant_velocity"),
            on=["player_role", "rows"],
            suffixes=("_position_hold", "_constant_velocity"),
        ),
        "by_direction": grouped_metrics(validation_outputs, ["play_direction"], "position_hold").merge(
            grouped_metrics(validation_outputs, ["play_direction"], "constant_velocity"),
            on=["play_direction", "rows"],
            suffixes=("_position_hold", "_constant_velocity"),
        ),
        "by_player_seen": grouped_metrics(validation_outputs, ["player_seen_in_dev_train"], "position_hold").merge(
            grouped_metrics(validation_outputs, ["player_seen_in_dev_train"], "constant_velocity"),
            on=["player_seen_in_dev_train", "rows"],
            suffixes=("_position_hold", "_constant_velocity"),
        ),
    }

    per_sequence_rows = []
    for keys, group in validation_outputs.groupby(KEYS, sort=False):
        row = dict(zip(KEYS, keys))
        row.update(
            {
                "player_role": group["player_role"].iloc[0],
                "play_direction": group["play_direction"].iloc[0],
                "input_length": int(group["input_length"].iloc[0]),
                "input_last_frame": int(group["input_last_frame"].iloc[0]),
                "num_frames_output": int(group["num_frames_output"].iloc[0]),
                "player_seen_in_dev_train": bool(group["player_seen_in_dev_train"].iloc[0]),
                "position_hold_rmse_yards": metric_bundle(group, "position_hold_error_x", "position_hold_error_y")["coordinate_rmse_yards"],
                "constant_velocity_rmse_yards": metric_bundle(group, "constant_velocity_error_x", "constant_velocity_error_y")["coordinate_rmse_yards"],
            }
        )
        row["rows"] = len(group)
        per_sequence_rows.append(row)
    sequence_metrics = pd.DataFrame(per_sequence_rows)

    hold_rmse = metrics["baselines"]["position_hold"]["coordinate_rmse_yards"]
    velocity_rmse = metrics["baselines"]["constant_velocity"]["coordinate_rmse_yards"]
    play_wins = 0
    play_count = 0
    for _, group in validation_outputs.groupby(["game_id", "play_id"], sort=False):
        hold_play = metric_bundle(group, "position_hold_error_x", "position_hold_error_y")["coordinate_rmse_yards"]
        velocity_play = metric_bundle(group, "constant_velocity_error_x", "constant_velocity_error_y")["coordinate_rmse_yards"]
        play_wins += int(velocity_play < hold_play)
        play_count += 1
    row_hold_error = np.hypot(
        validation_outputs["position_hold_error_x"].to_numpy(dtype=np.float64),
        validation_outputs["position_hold_error_y"].to_numpy(dtype=np.float64),
    )
    row_velocity_error = np.hypot(
        validation_outputs["constant_velocity_error_x"].to_numpy(dtype=np.float64),
        validation_outputs["constant_velocity_error_y"].to_numpy(dtype=np.float64),
    )
    metrics["baseline_comparison"] = {
        "constant_velocity_rmse_reduction_percent_vs_position_hold": float(100.0 * (hold_rmse - velocity_rmse) / hold_rmse),
        "constant_velocity_lower_row_error_fraction": float(np.mean(row_velocity_error < row_hold_error)),
        "target_player_sequences": int(len(sequence_metrics)),
        "constant_velocity_lower_rmse_sequences": int(
            (sequence_metrics["constant_velocity_rmse_yards"] < sequence_metrics["position_hold_rmse_yards"]).sum()
        ),
        "constant_velocity_lower_rmse_sequence_fraction": float(
            (sequence_metrics["constant_velocity_rmse_yards"] < sequence_metrics["position_hold_rmse_yards"]).mean()
        ),
        "plays": int(play_count),
        "constant_velocity_lower_rmse_plays": int(play_wins),
        "constant_velocity_lower_rmse_play_fraction": float(play_wins / play_count),
    }

    predictions_path = output_dir / "validation_predictions.csv"
    output_columns = [
        "game_id",
        "play_id",
        "nfl_id",
        "frame_id",
        "player_role",
        "play_direction",
        "input_length",
        "input_last_frame",
        "num_frames_output",
        "horizon_seconds",
        "origin_x",
        "origin_y",
        "s",
        "dir",
        "ball_land_x",
        "ball_land_y",
        "x",
        "y",
        "position_hold_x",
        "position_hold_y",
        "constant_velocity_x",
        "constant_velocity_y",
    ]
    validation_outputs[output_columns].to_csv(predictions_path, index=False)
    for name, table in diagnostics.items():
        table.to_csv(output_dir / f"metrics_{name}.csv", index=False)
    sequence_metrics.to_csv(output_dir / "metrics_by_target_sequence.csv", index=False)

    metrics_path = output_dir / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    metadata = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "prediction_features": ["last observed x", "last observed y", "last observed s", "last observed dir", "future frame_id / 10"],
        "position_hold_definition": "Predict the target player's final input x/y for every future frame.",
        "constant_velocity_definition": "origin_x + s*sin(dir*pi/180)*(future_frame_id/10), origin_y + s*cos(dir*pi/180)*(future_frame_id/10).",
        "coordinate_policy": "Raw field coordinates; no left/right transform and no clipping.",
        "label_policy": "Only dev-validation output rows are retained for scoring. Development-training labels and final-holdout labels are not read into the scorer.",
        "validation_predictions_sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        "split_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Results written to: {output_dir}")


if __name__ == "__main__":
    main()
