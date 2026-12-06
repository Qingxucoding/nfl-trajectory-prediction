from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from residual_model import (
    FEATURE_NAMES,
    KEYS,
    StandardizedRidgeResidual,
    attach_target_rows,
    build_feature_matrix,
    make_target_context,
    reconstruct_positions,
)
from run_baselines import (
    INPUT_COLUMNS,
    OUTPUT_COLUMNS,
    make_split,
    metric_bundle,
    project_data_dir,
    read_game_chunks,
)
from trajectory import constant_velocity_coordinates, velocity_components


FROZEN_TRAIN_TARGET_ROWS = 393_686
FROZEN_VALIDATION_TARGET_ROWS = 82_702
RIDGE_ALPHA = 100.0
HOLDOUT_GAME_IDS_SHA256 = "7d46d09e4816a246f49b75f209096c13e18f9f546e49e8a1e85cbdcd893dc11d"


def load_target_histories(data_dir: Path, game_ids: set[int]) -> pd.DataFrame:
    pieces = []
    for week in range(1, 19):
        path = data_dir / "train" / f"input_2023_w{week:02d}.csv"
        for chunk in pd.read_csv(path, usecols=INPUT_COLUMNS, chunksize=100_000):
            mask = chunk["game_id"].isin(game_ids) & chunk["player_to_predict"]
            if mask.any():
                pieces.append(chunk.loc[mask].copy())
    if not pieces:
        raise ValueError("No target-player histories were loaded")
    return pd.concat(pieces, ignore_index=True)


def load_future_labels(data_dir: Path, game_ids: set[int]) -> pd.DataFrame:
    pieces = []
    for week in range(1, 19):
        path = data_dir / "train" / f"output_2023_w{week:02d}.csv"
        pieces.append(read_game_chunks(path, OUTPUT_COLUMNS, game_ids))
    frame = pd.concat(pieces, ignore_index=True)
    if frame.empty:
        raise ValueError("No target labels were loaded for the requested development split")
    return frame


def load_player_ids(data_dir: Path, game_ids: set[int]) -> set[int]:
    player_ids: set[int] = set()
    for week in range(1, 19):
        path = data_dir / "train" / f"input_2023_w{week:02d}.csv"
        rows = read_game_chunks(path, ["game_id", "nfl_id"], game_ids, chunksize=200_000)
        player_ids.update(rows["nfl_id"].astype("int64").unique().tolist())
    return player_ids


def coordinate_rmse(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != 2:
        raise ValueError("truth and prediction must have the same (n_rows, 2) shape")
    delta = prediction - truth
    count = len(truth)
    return {
        "rows": int(count),
        "coordinate_rmse_yards": float(np.sqrt(np.sum(delta[:, 0] ** 2 + delta[:, 1] ** 2) / (2.0 * count))),
        "x_rmse_yards": float(np.sqrt(np.mean(delta[:, 0] ** 2))),
        "y_rmse_yards": float(np.sqrt(np.mean(delta[:, 1] ** 2))),
        "mean_euclidean_error_yards": float(np.mean(np.linalg.norm(delta, axis=1))),
    }


def grouped_metrics(rows: pd.DataFrame, truth: np.ndarray, prediction: np.ndarray, columns: list[str]) -> pd.DataFrame:
    scored = rows[columns].copy().reset_index(drop=True)
    scored["true_x"] = truth[:, 0]
    scored["true_y"] = truth[:, 1]
    scored["pred_x"] = prediction[:, 0]
    scored["pred_y"] = prediction[:, 1]
    result = []
    for keys, group in scored.groupby(columns, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(columns, keys))
        row.update(coordinate_rmse(group[["true_x", "true_y"]].to_numpy(), group[["pred_x", "pred_y"]].to_numpy()))
        result.append(row)
    return pd.DataFrame(result)


def boundary_summary(rows: pd.DataFrame, coords: np.ndarray, truth: np.ndarray) -> dict[str, int | float]:
    x, y = coords[:, 0], coords[:, 1]
    outside_x = (x < 0) | (x > 120)
    outside_y = (y < 0) | (y > 160.0 / 3.0)
    truth_outside = (truth[:, 0] < 0) | (truth[:, 0] > 120) | (truth[:, 1] < 0) | (truth[:, 1] > 160.0 / 3.0)
    return {
        "prediction_rows_outside_field": int((outside_x | outside_y).sum()),
        "x_predictions_outside_0_120": int(outside_x.sum()),
        "y_predictions_outside_0_53p333": int(outside_y.sum()),
        "max_x_overshoot_yards": float(max(0.0, -x.min(), x.max() - 120.0)),
        "max_y_overshoot_yards": float(max(0.0, -y.min(), y.max() - 160.0 / 3.0)),
        "truth_rows_outside_field": int(truth_outside.sum()),
        "clipped_rows": 0,
    }


def residual_sign_self_test() -> dict[str, object]:
    baseline = np.asarray([[10.0, 20.0], [4.0, 7.0]], dtype=np.float64)
    truth = np.asarray([[13.0, 17.0], [2.0, 12.0]], dtype=np.float64)
    residual = truth - baseline
    if not np.array_equal(residual, np.asarray([[3.0, -3.0], [-2.0, 5.0]])):
        raise AssertionError("Synthetic residual sign test failed")
    if not np.array_equal(reconstruct_positions(baseline, residual), truth):
        raise AssertionError("Adding a true-minus-baseline residual did not reconstruct truth")
    if not np.array_equal(reconstruct_positions(baseline, np.zeros_like(baseline)), baseline):
        raise AssertionError("Zero residual must reproduce the kinematic baseline")
    vx, vy = velocity_components(np.asarray([2.0, 2.0, 2.0]), np.asarray([0.0, 90.0, 360.0]))
    if not np.allclose(vx, [0.0, 2.0, 0.0], rtol=0, atol=1e-12) or not np.allclose(
        vy, [2.0, 0.0, 2.0], rtol=0, atol=1e-12
    ):
        raise AssertionError("Direction-angle convention check failed")
    first_x, first_y = constant_velocity_coordinates([1.0], [2.0], [2.0], [0.0], [1])
    if not np.allclose(first_x, [1.0], rtol=0, atol=1e-12) or not np.allclose(
        first_y, [2.2], rtol=0, atol=1e-12
    ):
        raise AssertionError("Future frame 1 must correspond to 0.1 seconds")
    return {
        "residual_definition": "true_position - constant_velocity_position",
        "reconstruction": "constant_velocity_position + predicted_residual",
        "synthetic_positive_negative_components_passed": True,
        "zero_residual_equals_baseline_passed": True,
        "direction_degrees_and_0_360_wrap_passed": True,
        "future_frame_1_is_0p1_seconds_passed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a first CPU residual model for Option B.")
    parser.add_argument("--data-dir", type=Path, default=project_data_dir())
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--baseline-results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    baseline_dir = args.baseline_results_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = baseline_dir / "split_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen baseline split not found: {manifest_path}")
    persisted_manifest = pd.read_csv(manifest_path)
    generated_manifest, generated_split = make_split(data_dir)
    frozen_columns = ["game_id", "split", "permutation_order", "seed"]
    persisted = persisted_manifest[frozen_columns].sort_values("permutation_order").reset_index(drop=True)
    generated = generated_manifest[frozen_columns].sort_values("permutation_order").reset_index(drop=True)
    if not persisted.equals(generated):
        raise ValueError("The persisted game split differs from the frozen PCG64(2026) split")
    split_ids = {
        split: set(persisted.loc[persisted["split"] == split, "game_id"].astype("int64"))
        for split in ("dev_train", "dev_validation", "final_holdout")
    }
    if len(split_ids["dev_train"]) != 190 or len(split_ids["dev_validation"]) != 41 or len(split_ids["final_holdout"]) != 41:
        raise ValueError("Persisted split sizes do not match 190/41/41")
    if split_ids["dev_train"] & split_ids["dev_validation"] or split_ids["dev_train"] & split_ids["final_holdout"] or split_ids["dev_validation"] & split_ids["final_holdout"]:
        raise ValueError("Frozen game splits overlap")

    baseline_metrics_path = baseline_dir / "baseline_metrics.json"
    baseline_predictions_path = baseline_dir / "validation_predictions.csv"
    if not baseline_metrics_path.is_file() or not baseline_predictions_path.is_file():
        raise FileNotFoundError("Run the CPU baselines first to create their frozen validation predictions")
    baseline_metrics = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
    if baseline_metrics["split"]["validation_game_ids_sha256"] != "321501ac305db7648599c82ea0794d430dafd4123ff483cbda411d4dc3d6d413":
        raise ValueError("Validation game list does not match the frozen split fingerprint")
    validation_baseline_rows = pd.read_csv(baseline_predictions_path)
    if not set(validation_baseline_rows["game_id"].unique()).issubset(split_ids["dev_validation"]):
        raise ValueError("Baseline validation artifact contains a non-validation game")
    if validation_baseline_rows.duplicated(KEYS + ["frame_id"]).any():
        raise ValueError("Baseline validation artifact contains duplicate target keys")
    required_validation = [
        *KEYS,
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
        "constant_velocity_x",
        "constant_velocity_y",
    ]
    if validation_baseline_rows[required_validation].isna().any().any():
        raise ValueError("Baseline validation artifact is missing residual-model context or labels")
    validation_rows = validation_baseline_rows.rename(columns={"x": "true_x", "y": "true_y"}).copy()

    # Load only target-player histories and labels from development-training games.
    train_input_histories = load_target_histories(data_dir, split_ids["dev_train"])
    train_context = make_target_context(train_input_histories)
    if not set(train_context["game_id"].unique()).issubset(split_ids["dev_train"]):
        raise AssertionError("A non-training game entered the training context")
    train_labels = load_future_labels(data_dir, split_ids["dev_train"])
    train_rows = attach_target_rows(train_context, train_labels, require_complete_horizon=True)
    if train_rows["game_id"].isin(split_ids["dev_validation"] | split_ids["final_holdout"]).any():
        raise AssertionError("Training labels contain validation or final-holdout games")
    if validation_rows["game_id"].isin(split_ids["dev_train"] | split_ids["final_holdout"]).any():
        raise AssertionError("Validation rows contain training or final-holdout games")
    if len(train_rows) != FROZEN_TRAIN_TARGET_ROWS or len(validation_rows) != FROZEN_VALIDATION_TARGET_ROWS:
        raise ValueError(
            f"Unexpected row counts: train={len(train_rows)}, validation={len(validation_rows)}; "
            f"expected {FROZEN_TRAIN_TARGET_ROWS}/{FROZEN_VALIDATION_TARGET_ROWS}"
        )
    train_player_ids = load_player_ids(data_dir, split_ids["dev_train"])
    if "player_seen_in_dev_train" in validation_rows.columns:
        expected_seen = validation_rows["nfl_id"].isin(train_player_ids).to_numpy()
        if not np.array_equal(expected_seen, validation_rows["player_seen_in_dev_train"].to_numpy(dtype=bool)):
            raise AssertionError("Player-seen diagnostic differs from the frozen baseline run")

    # The saved baseline artifact is the authoritative validation key list and baseline prediction.
    recomputed_cv = np.column_stack(
        [
            validation_rows["origin_x"].to_numpy(dtype=np.float64)
            + validation_rows["s"].to_numpy(dtype=np.float64)
            * np.sin(np.deg2rad(validation_rows["dir"].to_numpy(dtype=np.float64)))
            * validation_rows["frame_id"].to_numpy(dtype=np.float64)
            / 10.0,
            validation_rows["origin_y"].to_numpy(dtype=np.float64)
            + validation_rows["s"].to_numpy(dtype=np.float64)
            * np.cos(np.deg2rad(validation_rows["dir"].to_numpy(dtype=np.float64)))
            * validation_rows["frame_id"].to_numpy(dtype=np.float64)
            / 10.0,
        ]
    )
    saved_cv = validation_rows[["constant_velocity_x", "constant_velocity_y"]].to_numpy(dtype=np.float64)
    if not np.allclose(recomputed_cv, saved_cv, rtol=0, atol=1e-10):
        raise AssertionError("Shared constant-velocity formula differs from the frozen baseline artifact")

    context_columns = [
        *KEYS,
        "origin_x",
        "origin_y",
        "s",
        "dir",
        "input_last_frame",
        "input_length",
        "num_frames_output",
        "play_direction",
        "player_role",
        "ball_land_x",
        "ball_land_y",
    ]
    within_sequence_variation = validation_rows.groupby(KEYS, sort=False)[
        [column for column in context_columns if column not in KEYS]
    ].nunique(dropna=False)
    if (within_sequence_variation > 1).any().any():
        raise AssertionError("Frozen validation context changes within a target-player sequence")
    validation_context = validation_rows[context_columns].drop_duplicates(KEYS).copy()
    validation_target_keys = validation_rows[KEYS + ["frame_id"]].copy()
    validation_inference_rows = attach_target_rows(
        validation_context, validation_target_keys, require_complete_horizon=True
    )
    if not validation_inference_rows[KEYS + ["frame_id"]].reset_index(drop=True).equals(
        validation_rows[KEYS + ["frame_id"]].reset_index(drop=True)
    ):
        raise AssertionError("Label-free prediction interface changed the frozen validation target order")
    if {"true_x", "true_y", "residual_x", "residual_y"}.intersection(validation_inference_rows.columns):
        raise AssertionError("Future labels entered the prediction interface")
    interface_cv = validation_inference_rows[["constant_velocity_x", "constant_velocity_y"]].to_numpy(
        dtype=np.float64
    )
    if not np.allclose(interface_cv, saved_cv, rtol=0, atol=1e-10):
        raise AssertionError("Label-free prediction interface changed the shared baseline coordinates")

    sign_checks = residual_sign_self_test()
    feature_probe = train_rows.head(8).copy()
    feature_probe_matrix = build_feature_matrix(feature_probe)
    feature_probe["true_x"] = feature_probe["true_x"] + 1000.0
    feature_probe["true_y"] = feature_probe["true_y"] - 1000.0
    feature_probe["residual_x"] = feature_probe["residual_x"] + 500.0
    feature_probe["residual_y"] = feature_probe["residual_y"] - 500.0
    if not np.array_equal(feature_probe_matrix, build_feature_matrix(feature_probe)):
        raise AssertionError("Future labels changed the prediction feature matrix")
    alpha = RIDGE_ALPHA
    model = StandardizedRidgeResidual(alpha=alpha).fit(train_rows)
    model_path = output_dir / "residual_ridge_model.npz"
    model.save(model_path)
    reloaded = StandardizedRidgeResidual.load(model_path)
    predicted_residual = reloaded.predict_residual(validation_inference_rows)
    final_positions = reloaded.predict_positions(validation_inference_rows)
    reconstructed = reconstruct_positions(saved_cv, predicted_residual)
    if not np.allclose(final_positions, reconstructed, rtol=0, atol=1e-12):
        raise AssertionError("Prediction interface does not add predicted residual to the baseline")
    if not np.allclose(reloaded.predict_positions(validation_inference_rows), final_positions, rtol=0, atol=1e-12):
        raise AssertionError("Saved/reloaded model predictions changed")
    truth = validation_rows[["true_x", "true_y"]].to_numpy(dtype=np.float64)
    if not np.isfinite(final_positions).all():
        raise AssertionError("Residual model produced non-finite validation predictions")

    baseline_position_hold = validation_rows[["position_hold_x", "position_hold_y"]].to_numpy(dtype=np.float64)
    score_baselines = {
        "position_hold": coordinate_rmse(truth, baseline_position_hold),
        "constant_velocity": coordinate_rmse(truth, saved_cv),
        "ridge_residual": coordinate_rmse(truth, final_positions),
    }
    if score_baselines["constant_velocity"]["coordinate_rmse_yards"] != baseline_metrics["baselines"]["constant_velocity"]["coordinate_rmse_yards"]:
        raise AssertionError("Frozen constant-velocity validation RMSE changed")

    def out_of_field_play_count(frame: pd.DataFrame) -> int:
        plays = frame[["game_id", "play_id", "ball_land_x", "ball_land_y"]].drop_duplicates(["game_id", "play_id"])
        outside = (
            (plays["ball_land_x"] < 0)
            | (plays["ball_land_x"] > 120)
            | (plays["ball_land_y"] < 0)
            | (plays["ball_land_y"] > 160.0 / 3.0)
        )
        return int(outside.sum())

    validation_target_context = validation_rows.drop_duplicates(KEYS)

    result_rows = validation_rows[[
        *KEYS,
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
        "true_x",
        "true_y",
        "constant_velocity_x",
        "constant_velocity_y",
    ]].copy()
    result_rows["residual_true_x"] = truth[:, 0] - saved_cv[:, 0]
    result_rows["residual_true_y"] = truth[:, 1] - saved_cv[:, 1]
    result_rows["residual_pred_x"] = predicted_residual[:, 0]
    result_rows["residual_pred_y"] = predicted_residual[:, 1]
    result_rows["ridge_residual_x"] = final_positions[:, 0]
    result_rows["ridge_residual_y"] = final_positions[:, 1]

    result_rows["player_seen_in_dev_train"] = result_rows["nfl_id"].isin(train_player_ids)
    result_rows["horizon_bin"] = pd.cut(
        result_rows["frame_id"].astype(int),
        bins=[0, 5, 10, 20, 40, np.inf],
        labels=["01-05", "06-10", "11-20", "21-40", "41+"],
    ).astype(str)

    by_horizon = grouped_metrics(result_rows, truth, final_positions, ["horizon_bin"])
    by_role = grouped_metrics(result_rows, truth, final_positions, ["player_role"])
    by_direction = grouped_metrics(result_rows, truth, final_positions, ["play_direction"])
    by_seen_player = grouped_metrics(result_rows, truth, final_positions, ["player_seen_in_dev_train"])
    for name, table in {
        "residual_metrics_by_horizon.csv": by_horizon,
        "residual_metrics_by_role.csv": by_role,
        "residual_metrics_by_direction.csv": by_direction,
        "residual_metrics_by_player_seen.csv": by_seen_player,
    }.items():
        table.to_csv(output_dir / name, index=False)

    comparison_specs = [
        ("horizon", "metrics_by_horizon.csv", "horizon_bin", by_horizon),
        ("role", "metrics_by_role.csv", "player_role", by_role),
        ("direction", "metrics_by_direction.csv", "play_direction", by_direction),
        ("player_seen", "metrics_by_player_seen.csv", "player_seen_in_dev_train", by_seen_player),
    ]
    for suffix, baseline_name, group_key, residual_table in comparison_specs:
        baseline_table = pd.read_csv(baseline_dir / baseline_name)
        if group_key == "player_seen_in_dev_train":
            baseline_table[group_key] = baseline_table[group_key].astype(bool)
        comparison = baseline_table[[group_key, "rows", "coordinate_rmse_yards_constant_velocity"]].merge(
            residual_table[[group_key, "rows", "coordinate_rmse_yards"]],
            on=[group_key, "rows"],
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if (comparison["_merge"] != "both").any():
            raise AssertionError(f"Baseline and residual diagnostic groups differ: {suffix}")
        comparison = comparison.drop(columns="_merge").rename(
            columns={
                "coordinate_rmse_yards_constant_velocity": "constant_velocity_rmse_yards",
                "coordinate_rmse_yards": "ridge_residual_rmse_yards",
            }
        )
        comparison["rmse_change_ridge_minus_cv_yards"] = (
            comparison["ridge_residual_rmse_yards"] - comparison["constant_velocity_rmse_yards"]
        )
        comparison["rmse_reduction_percent_vs_cv"] = 100.0 * (
            comparison["constant_velocity_rmse_yards"] - comparison["ridge_residual_rmse_yards"]
        ) / comparison["constant_velocity_rmse_yards"]
        comparison.to_csv(output_dir / f"residual_comparison_by_{suffix}.csv", index=False)

    per_sequence = []
    error_x = final_positions[:, 0] - truth[:, 0]
    error_y = final_positions[:, 1] - truth[:, 1]
    result_rows["ridge_error_x"] = error_x
    result_rows["ridge_error_y"] = error_y
    result_rows["cv_error_x"] = saved_cv[:, 0] - truth[:, 0]
    result_rows["cv_error_y"] = saved_cv[:, 1] - truth[:, 1]
    for key, group in result_rows.groupby(KEYS, sort=False):
        row = dict(zip(KEYS, key))
        row.update({
            "player_role": group["player_role"].iloc[0],
            "play_direction": group["play_direction"].iloc[0],
            "input_length": int(group["input_length"].iloc[0]),
            "num_frames_output": int(group["num_frames_output"].iloc[0]),
            "ridge_residual_rmse_yards": coordinate_rmse(
                group[["true_x", "true_y"]].to_numpy(),
                group[["ridge_residual_x", "ridge_residual_y"]].to_numpy(),
            )["coordinate_rmse_yards"],
            "constant_velocity_rmse_yards": coordinate_rmse(
                group[["true_x", "true_y"]].to_numpy(),
                group[["constant_velocity_x", "constant_velocity_y"]].to_numpy(),
            )["coordinate_rmse_yards"],
        })
        row["rows"] = len(group)
        per_sequence.append(row)
    per_sequence_frame = pd.DataFrame(per_sequence)
    per_sequence_frame.to_csv(output_dir / "residual_metrics_by_target_sequence.csv", index=False)

    baseline_error = saved_cv - truth
    residual_error = final_positions - truth
    baseline_row_error = np.linalg.norm(baseline_error, axis=1)
    residual_row_error = np.linalg.norm(residual_error, axis=1)
    sequence_improved = per_sequence_frame["ridge_residual_rmse_yards"] < per_sequence_frame["constant_velocity_rmse_yards"]
    metrics = {
        "model": {
            "type": "Standardized multi-output Ridge regression (NumPy CPU)",
            "alpha": alpha,
            "fit_rows": int(len(train_rows)),
            "validation_rows": int(len(validation_rows)),
            "feature_names": FEATURE_NAMES,
            "feature_interface_source_columns": [
                "last input x/y, s, dir, future frame_id, ball_land_x/y, player_role, play_direction"
            ],
            "excluded_features": ["nfl_id", "player_name", "o", "a", "future labels", "other players' future positions"],
            "feature_scaling": "mean/std fitted on dev-train rows only; zero-variance scale set to 1",
            "training_objective": "equal-row squared error for residual_x and residual_y with alpha * coefficient L2 penalty; unregularized intercept",
            "residual_target": "residual_x = true_x - constant_velocity_x; residual_y = true_y - constant_velocity_y",
            "reconstruction": "ridge_residual_x/y = constant_velocity_x/y + predicted_residual_x/y",
            "training_games": 190,
            "validation_games": 41,
            "final_holdout_games": 41,
            "final_holdout_labels_used": False,
        },
        "checks": {
            "residual_sign": sign_checks,
            "zero_residual_reconstructs_baseline": True,
            "true_residual_reconstructs_truth": True,
            "validation_games_disjoint_from_training_and_holdout": True,
            "validation_keys_match_frozen_baseline_artifact": True,
            "validation_prediction_interface_has_no_labels": True,
            "future_labels_do_not_change_feature_matrix": True,
            "saved_model_reload_predictions_match": True,
            "training_feature_scaler_uses_dev_train_only": True,
            "angle_and_time_unit_smoke_tests_passed": True,
            "all_predictions_finite": True,
            "predictions_clipped": False,
        },
        "scores": score_baselines,
        "comparison": {
            "ridge_rmse_change_yards_vs_constant_velocity": float(
                score_baselines["ridge_residual"]["coordinate_rmse_yards"]
                - score_baselines["constant_velocity"]["coordinate_rmse_yards"]
            ),
            "ridge_rmse_reduction_percent_vs_constant_velocity": float(
                100.0
                * (
                    score_baselines["constant_velocity"]["coordinate_rmse_yards"]
                    - score_baselines["ridge_residual"]["coordinate_rmse_yards"]
                )
                / score_baselines["constant_velocity"]["coordinate_rmse_yards"]
            ),
            "ridge_lower_row_error_fraction": float(np.mean(residual_row_error < baseline_row_error)),
            "target_player_sequences": int(len(per_sequence_frame)),
            "ridge_lower_rmse_sequences": int(sequence_improved.sum()),
            "ridge_lower_rmse_sequence_fraction": float(sequence_improved.mean()),
        },
        "boundary_checks": {
            "validation_horizon_max_frames": int(validation_rows["frame_id"].max()),
            "validation_sequences_over_48_frames": int(
                validation_rows.loc[validation_rows["frame_id"] == 1, "num_frames_output"].gt(48).sum()
            ),
            "dev_train_target_sequences": int(len(train_context)),
            "dev_train_target_rows": int(len(train_rows)),
            "dev_train_horizon_max_frames": int(train_context["num_frames_output"].max()),
            "dev_train_sequences_over_48_frames": int(train_context["num_frames_output"].gt(48).sum()),
            "dev_train_zero_speed_target_sequences": int((train_context["s"] == 0).sum()),
            "validation_zero_speed_target_sequences": int((validation_target_context["s"] == 0).sum()),
            "dev_train_ball_landing_plays_outside_field": out_of_field_play_count(train_context),
            "validation_ball_landing_plays_outside_field": out_of_field_play_count(validation_target_context),
            "dev_train_target_label_rows_outside_field": int(
                (
                    (train_rows["true_x"] < 0)
                    | (train_rows["true_x"] > 120)
                    | (train_rows["true_y"] < 0)
                    | (train_rows["true_y"] > 160.0 / 3.0)
                ).sum()
            ),
            "constant_velocity": boundary_summary(validation_rows, saved_cv, truth),
            "ridge_residual": boundary_summary(validation_rows, final_positions, truth),
        },
    }

    prediction_columns = [
        *KEYS,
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
        "true_x",
        "true_y",
        "constant_velocity_x",
        "constant_velocity_y",
        "residual_true_x",
        "residual_true_y",
        "residual_pred_x",
        "residual_pred_y",
        "ridge_residual_x",
        "ridge_residual_y",
        "horizon_bin",
        "player_seen_in_dev_train",
    ]
    result_path = output_dir / "residual_validation_predictions.csv"
    result_rows[prediction_columns].to_csv(result_path, index=False)
    (output_dir / "residual_model_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    metadata = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "data_dir": str(data_dir),
        "feature_schema": FEATURE_NAMES,
        "frozen_validation_game_ids_sha256": baseline_metrics["split"]["validation_game_ids_sha256"],
        "baseline_predictions_sha256": hashlib.sha256(baseline_predictions_path.read_bytes()).hexdigest(),
        "residual_validation_predictions_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "model_file": model_path.name,
        "model_file_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    (output_dir / "residual_run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Residual results written to: {output_dir}")


if __name__ == "__main__":
    main()
