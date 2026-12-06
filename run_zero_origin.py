"""One pre-specified zero-origin fit and one explicit ball-feature ablation."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from residual_model import FUTURE_KEYS, KEYS, StandardizedRidgeResidual, build_feature_matrix
from run_baselines import project_data_dir, sha256_game_ids
from run_residual_model import load_target_histories, load_future_labels, coordinate_rmse
from zero_origin_model import (
    BASE_CONTEXT, BALL_FEATURES, ZeroOriginRidge, feature_names, features, inference_rows, make_context,
)


BASE = Path(__file__).resolve().parent
OLD_RESULTS = BASE / "results"
OUTPUT = OLD_RESULTS / "zero_origin_v1"
ALPHA = 100.0
FROZEN_HASHES = {
    "dev_train": "cadd4853d7531b18d8c72afab36fcc8e2582dbb92177438612c64a128e324804",
    "dev_validation": "321501ac305db7648599c82ea0794d430dafd4123ff483cbda411d4dc3d6d413",
    "final_holdout": "7d46d09e4816a246f49b75f209096c13e18f9f546e49e8a1e85cbdcd893dc11d",
}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def target_hash(rows: pd.DataFrame) -> str:
    return hashlib.sha256(rows[FUTURE_KEYS].to_csv(index=False).encode("ascii")).hexdigest()


def evaluate_groups(rows: pd.DataFrame, truth: np.ndarray, predictions: dict[str, np.ndarray],
                    group_columns: list[str]) -> pd.DataFrame:
    records = []
    for key, indices in rows.groupby(group_columns, sort=True, dropna=False).indices.items():
        keys = key if isinstance(key, tuple) else (key,)
        record = dict(zip(group_columns, keys))
        record["rows"] = len(indices)
        for name, prediction in predictions.items():
            record[name + "_rmse"] = coordinate_rmse(truth[indices], prediction[indices])["coordinate_rmse_yards"]
        records.append(record)
    return pd.DataFrame(records)


def pair_summary(table: pd.DataFrame, candidate: str, reference: str) -> dict:
    change = table[candidate + "_rmse"] - table[reference + "_rmse"]
    return {
        "games": len(table), "improved_games": int((change < 0).sum()),
        "worsened_games": int((change > 0).sum()),
        "rmse_change_min_median_max_yards": [float(change.min()), float(change.median()), float(change.max())],
    }


def main() -> None:
    start = time.perf_counter()
    if (OUTPUT / "metrics.json").exists():
        raise FileExistsError("Completed zero_origin_v1 results already exist; do not silently overwrite this experiment")
    original_files = [
        "split_manifest.csv", "baseline_metrics.json", "validation_predictions.csv", "run_metadata.json",
        "residual_ridge_model.npz", "residual_model_metrics.json", "residual_validation_predictions.csv",
        "residual_run_metadata.json",
    ]
    original_hashes = {name: file_hash(OLD_RESULTS / name) for name in original_files}
    manifest = pd.read_csv(OLD_RESULTS / "split_manifest.csv")
    if len(manifest) != 272 or not manifest.game_id.is_unique:
        raise ValueError("Invalid frozen split manifest")
    split = {name: set(manifest.loc[manifest.split == name, "game_id"]) for name in FROZEN_HASHES}
    if [len(split[name]) for name in FROZEN_HASHES] != [190, 41, 41]:
        raise ValueError("Frozen split sizes changed")
    for name, ids in split.items():
        if sha256_game_ids(ids) != FROZEN_HASHES[name]:
            raise ValueError(f"Frozen game assignment changed: {name}")
    if any(split[a] & split[b] for a, b in [
        ("dev_train", "dev_validation"), ("dev_train", "final_holdout"), ("dev_validation", "final_holdout")
    ]):
        raise ValueError("Game split overlap")

    specification = {
        "experiment": "zero_origin_v1", "date": "2026-11-22", "alpha": ALPHA,
        "formula": "r_hat = t * (b + ((phi - train_mean) / train_std) @ W)",
        "design_matrix": "D = t[:, None] * [1, standardized(phi)]",
        "objective": "sum_i ||(true_i - CV_i) - D_i @ coefficients||^2 + 100 * ||W||_F^2",
        "coefficient_b_penalized": False,
        "target_divided_by_time": False, "row_weights": "equal per future target row",
        "scaler": "dev_train only; population std; zero-variance feature scale set to 1",
        "full_feature_names": feature_names(True), "ablation_feature_names": feature_names(False),
        "removed_ball_features": sorted(BALL_FEATURES),
        "interpretation": "New time-gated function family: original t^2 and t*ball features produce t^3 and t^2*ball terms.",
        "new_project_fits": 2, "parameter_search": False, "threshold_search": False,
        "coordinates": "raw yards; no left/right normalization; no clipping",
        "frozen_game_hashes": FROZEN_HASHES, "original_artifact_hashes": original_hashes,
        "protected_sources": {name: file_hash(BASE / name) for name in [
            "residual_model.py", "trajectory.py", "run_baselines.py", "run_residual_model.py"
        ]},
        "implementation_hashes": {name: file_hash(BASE / name) for name in [
            "zero_origin_model.py", "run_zero_origin.py", "test_zero_origin.py"
        ]},
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    spec_path = OUTPUT / "experiment_spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text(encoding="utf-8")) != specification:
        raise ValueError("Existing specification differs; do not change the experiment after observing scores")
    # Persist the formula, feature lists, alpha and protected fingerprints BEFORE any fitting.
    spec_path.write_text(json.dumps(specification, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Frozen experiment specification saved; loading development training inputs and labels.", flush=True)

    data_dir = project_data_dir()
    histories = load_target_histories(data_dir, split["dev_train"])
    labels = load_future_labels(data_dir, split["dev_train"])
    train_context = make_context(histories, True)
    train_context_no_ball = make_context(histories.drop(columns=["ball_land_x", "ball_land_y"]), False)
    train_keys = labels[FUTURE_KEYS].copy()
    train_full = inference_rows(train_context, train_keys, True)
    train_no_ball = inference_rows(train_context_no_ball, train_keys, False)
    if len(train_full) != 393686 or len(train_no_ball) != len(train_full):
        raise ValueError("Training target row counts changed")
    if not train_full[FUTURE_KEYS].equals(train_no_ball[FUTURE_KEYS]) or not train_full[FUTURE_KEYS].equals(train_keys):
        raise ValueError("Full and ablated training keys/order differ")
    if set(train_full.game_id) != split["dev_train"] or set(labels.game_id) != split["dev_train"]:
        raise ValueError("Non-training games in fit rows or labels")
    if not np.array_equal(features(train_full, True), build_feature_matrix(train_full)):
        raise AssertionError("Full feature values differ from original Ridge feature definitions")
    baseline_train = train_full[["constant_velocity_x", "constant_velocity_y"]].to_numpy()
    y_train = labels[["x", "y"]].to_numpy(dtype=float) - baseline_train
    np.testing.assert_allclose(baseline_train + y_train, labels[["x", "y"]], rtol=0, atol=1e-12)

    frozen = pd.read_csv(OLD_RESULTS / "validation_predictions.csv")
    old = pd.read_csv(OLD_RESULTS / "residual_validation_predictions.csv")
    if len(frozen) != 82702 or not frozen[FUTURE_KEYS].equals(old[FUTURE_KEYS]):
        raise ValueError("Original model comparisons do not share the frozen validation target list")
    if set(frozen.game_id) != split["dev_validation"] or frozen.duplicated(FUTURE_KEYS).any():
        raise ValueError("Wrong validation games or duplicate keys")
    context_columns = KEYS + BASE_CONTEXT + ["ball_land_x", "ball_land_y"]
    if (frozen.groupby(KEYS)[[c for c in context_columns if c not in KEYS]].nunique(dropna=False) > 1).any().any():
        raise ValueError("Historical endpoint context varies across a target sequence")
    val_context = frozen[context_columns].drop_duplicates(KEYS)
    val_keys = frozen[FUTURE_KEYS].copy()
    val_full = inference_rows(val_context, val_keys, True)
    val_no_ball = inference_rows(val_context.drop(columns=["ball_land_x", "ball_land_y"]), val_keys, False)
    if not val_full[FUTURE_KEYS].equals(val_keys) or not val_no_ball[FUTURE_KEYS].equals(val_keys):
        raise ValueError("Inference target key order changed")
    cv = frozen[["constant_velocity_x", "constant_velocity_y"]].to_numpy()
    np.testing.assert_allclose(val_full[["constant_velocity_x", "constant_velocity_y"]], cv, rtol=0, atol=1e-10)
    old_model = StandardizedRidgeResidual.load(OLD_RESULTS / "residual_ridge_model.npz")
    old_positions = old_model.predict_positions(val_full)
    np.testing.assert_allclose(old_positions, old[["ridge_residual_x", "ridge_residual_y"]], rtol=0, atol=1e-10)

    predictions = {"constant_velocity": cv, "original_ridge": old_positions}
    models = {}
    fit_seconds = {}
    checks = {}
    for name, use_ball, train_rows, val_rows in [
        ("zero_origin_full", True, train_full, val_full),
        ("zero_origin_no_ball", False, train_no_ball, val_no_ball),
    ]:
        before_fit = time.perf_counter()
        model = ZeroOriginRidge(use_ball, ALPHA).fit(train_rows, y_train)
        fit_seconds[name] = time.perf_counter() - before_fit
        model_path = OUTPUT / (name + ".npz")
        model.save(model_path)
        loaded = ZeroOriginRidge.load(model_path)
        np.testing.assert_array_equal(model.predict_positions(val_rows), loaded.predict_positions(val_rows))
        predictions[name] = loaded.predict_positions(val_rows)
        models[name] = loaded

        # Test every existing target context at the physically known origin, without scoring it as future data.
        at_zero = val_rows.copy()
        at_zero["frame_id"], at_zero["horizon_seconds"] = 0, 0.
        np.testing.assert_array_equal(loaded.predict_residual(at_zero), np.zeros((len(at_zero), 2)))
        np.testing.assert_array_equal(loaded.predict_positions(at_zero), at_zero[["origin_x", "origin_y"]].to_numpy())
        zero_residual = np.zeros_like(cv)
        np.testing.assert_array_equal(cv + zero_residual, cv)
        forbidden = {"x", "y", "true_x", "true_y", "residual_x", "residual_y"}
        if forbidden & set(val_rows.columns):
            raise AssertionError("Labels entered the inference rows")
        injected = val_rows.copy()
        for col in forbidden:
            injected[col] = np.nan
        np.testing.assert_array_equal(loaded.predict_positions(injected), predictions[name])
        np.testing.assert_array_equal(loaded.mean, features(train_rows, use_ball).mean(axis=0))
        if not np.isfinite(loaded.predict_positions(train_rows.loc[train_rows.frame_id > 48])).all():
            raise AssertionError("Non-finite long-horizon training-row inference")
        checks[name] = {
            "zero_time_residual_exactly_zero": True, "zero_time_position_equals_history_endpoint": True,
            "label_free_validation_inference": True, "label_injection_does_not_change_predictions": True,
            "save_reload_identical": True, "train_only_scaler_verified": True,
            "all_validation_predictions_finite": bool(np.isfinite(predictions[name]).all()),
            "training_rows_beyond_48_frames_retained": int((train_rows.frame_id > 48).sum()),
            "all_long_horizon_outputs_finite": True,
        }
        print(f"Fitted {name}; saved and checked reload, zero origin and label isolation.", flush=True)

    no_ball = models["zero_origin_no_ball"]
    mutated = val_no_ball.copy()
    mutated["ball_land_x"], mutated["ball_land_y"] = np.nan, -9999.
    np.testing.assert_array_equal(no_ball.predict_positions(mutated), predictions["zero_origin_no_ball"])
    assert not ({"ball_land_x", "ball_land_y"} & set(val_no_ball.columns))
    checks["ablation_ball_columns_absent_and_mutation_invariant"] = True

    # Public example smoke test: historical inputs + required future keys, no labels or score.
    example_history = pd.read_csv(data_dir / "test_input.csv")
    example_targets = pd.read_csv(data_dir / "test.csv", dtype={"id": str})
    public_checks = {}
    for name, model in models.items():
        h = example_history if model.include_ball else example_history.drop(columns=["ball_land_x", "ball_land_y"])
        output = model.predict(h, example_targets)
        if len(output) != 5837 or not output.id.equals(example_targets.id):
            raise AssertionError("Example inference lost target rows or ID order")
        if not np.isfinite(output[["x", "y"]]).all().all():
            raise AssertionError("Example inference produced non-finite positions")
        public_checks[name] = {"target_rows": len(output), "ids_and_order_match": True, "finite": True,
                               "future_truth_used": False, "score_computed": False}

    truth = frozen[["x", "y"]].to_numpy(dtype=float)
    np.testing.assert_allclose(old[["true_x", "true_y"]], truth, rtol=0, atol=1e-12)
    scores = {name: coordinate_rmse(truth, position) for name, position in predictions.items()}
    old_metric = json.loads((OLD_RESULTS / "residual_model_metrics.json").read_text(encoding="utf-8"))
    for name, previous in [("constant_velocity", "constant_velocity"), ("original_ridge", "ridge_residual")]:
        if not np.isclose(scores[name]["coordinate_rmse_yards"], old_metric["scores"][previous]["coordinate_rmse_yards"], rtol=0, atol=1e-12):
            raise AssertionError("Reference score changed")
    diagnostics = val_keys.copy()
    diagnostics["horizon_bin"] = pd.cut(diagnostics.frame_id, [0, 5, 10, 20, np.inf],
                                        labels=["01-05", "06-10", "11-20", "21+"]).astype(str)
    diagnostics["player_role"] = val_full.player_role
    by_horizon = evaluate_groups(diagnostics, truth, predictions, ["horizon_bin"])
    by_frame = evaluate_groups(diagnostics, truth, predictions, ["frame_id"])
    by_game = evaluate_groups(diagnostics, truth, predictions, ["game_id"])
    short = diagnostics.frame_id.to_numpy() <= 5
    by_game_short = evaluate_groups(diagnostics.loc[short].reset_index(drop=True), truth[short],
                                    {name: array[short] for name, array in predictions.items()}, ["game_id"])
    for name, table in [("by_horizon", by_horizon), ("by_frame", by_frame),
                        ("by_game", by_game), ("by_game_first5", by_game_short)]:
        table.to_csv(OUTPUT / (name + ".csv"), index=False)

    boundary = {}
    for name, position in predictions.items():
        outside = (position[:, 0] < 0) | (position[:, 0] > 120) | (position[:, 1] < 0) | (position[:, 1] > 160. / 3.)
        boundary[name] = {"outside_field_rows": int(outside.sum()), "clipped_rows": 0,
                          "finite": bool(np.isfinite(position).all())}
    game_pairs = {
        "full_vs_cv": ("zero_origin_full", "constant_velocity"),
        "full_vs_original": ("zero_origin_full", "original_ridge"),
        "full_vs_no_ball": ("zero_origin_full", "zero_origin_no_ball"),
    }
    game_summary = {name: pair_summary(by_game, *pair) for name, pair in game_pairs.items()}
    short_game_summary = {name: pair_summary(by_game_short, *pair) for name, pair in game_pairs.items()}
    full_score = scores["zero_origin_full"]["coordinate_rmse_yards"]
    ablated_score = scores["zero_origin_no_ball"]["coordinate_rmse_yards"]
    metrics = {
        "scores": scores,
        "first5_scores": {name: coordinate_rmse(truth[short], position[short]) for name, position in predictions.items()},
        "by_game_comparison": game_summary, "by_game_first5_comparison": short_game_summary,
        "ablation": {"removed_features": sorted(BALL_FEATURES),
                     "rmse_increase_without_ball_yards": ablated_score - full_score,
                     "full_rmse_reduction_percent_vs_no_ball": 100 * (ablated_score - full_score) / ablated_score,
                     "scope": "Incremental value of explicit ball landing coordinate features in this fixed time-gated Ridge family."},
        "fit_rows": len(train_full), "validation_rows": len(val_full),
        "train_target_key_sha256": target_hash(train_full), "validation_target_key_sha256": target_hash(val_full),
        "fit_seconds": fit_seconds, "validation_horizon_max": int(val_full.frame_id.max()),
        "train_horizon_max": int(train_full.frame_id.max()), "holdout_evaluated": False,
        "checks": checks, "public_example_inference": public_checks, "boundaries": boundary,
        "total_seconds": time.perf_counter() - start,
    }
    output = val_keys.copy()
    output["true_x"], output["true_y"] = truth[:, 0], truth[:, 1]
    for name, position in predictions.items():
        output[name + "_x"], output[name + "_y"] = position[:, 0], position[:, 1]
    output.to_csv(OUTPUT / "validation_predictions.csv", index=False)
    for name, expected in original_hashes.items():
        if file_hash(OLD_RESULTS / name) != expected:
            raise AssertionError(f"Original artifact was modified: {name}")
    metrics["original_artifacts_unchanged"] = True
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("By-horizon comparison:\n" + by_horizon.to_string(index=False))


if __name__ == "__main__":
    main()
