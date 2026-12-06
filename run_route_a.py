"""One frozen Route-A experiment; prior models and final holdout stay untouched."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from residual_model import FUTURE_KEYS, KEYS
from route_a_model import NAMES, BALL_MASK, NONBALL_MASK, RouteARidge
from run_baselines import project_data_dir, sha256_game_ids
from run_residual_model import load_target_histories, load_future_labels, coordinate_rmse
from run_zero_origin import FROZEN_HASHES, evaluate_groups, pair_summary, file_hash, target_hash
from zero_origin_model import BASE_CONTEXT, ZeroOriginRidge, features, make_context, inference_rows


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
PREVIOUS = RESULTS / "zero_origin_v1"
OUTPUT = RESULTS / "route_a_v1"
TOLERANCE = 1e-10


def main() -> None:
    started = time.perf_counter()
    if (OUTPUT / "fit_started.json").exists() or (OUTPUT / "metrics.json").exists():
        raise FileExistsError("Route-A fitting has already been attempted; reuse artifacts, do not silently retrain")
    preserved = {
        str(path.relative_to(RESULTS)): file_hash(path)
        for path in RESULTS.rglob("*")
        if path.is_file() and OUTPUT not in path.parents
    }
    source = ZeroOriginRidge.load(PREVIOUS / "zero_origin_full.npz")
    if not source.include_ball or source.alpha != 100.:
        raise ValueError("Unexpected full zero-origin source model")
    manifest = pd.read_csv(RESULTS / "split_manifest.csv")
    if len(manifest) != 272 or not manifest.game_id.is_unique or not manifest.permutation_order.is_unique:
        raise ValueError("Invalid split manifest")
    split = {name: set(manifest.loc[manifest.split == name, "game_id"]) for name in FROZEN_HASHES}
    if [len(split[name]) for name in FROZEN_HASHES] != [190, 41, 41]:
        raise ValueError("Wrong split sizes")
    for name, ids in split.items():
        if sha256_game_ids(ids) != FROZEN_HASHES[name]:
            raise ValueError("Frozen game IDs changed")
    old_metrics = json.loads((PREVIOUS / "metrics.json").read_text(encoding="utf-8"))
    spec = {
        "experiment": "route_a_v1", "client_date": "2026-11-22",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "formula": "r_hat = t*(b + Z_nonball @ W_nonball) + t^2*(Z_ball @ W_ball)",
        "design": "D[:,0]=t; D[:,j+1]=Z[:,j]*t for nonball, Z[:,j]*t^2 for ball; original feature order",
        "features": NAMES,
        "nonball_features": [name for name, mask in zip(NAMES, NONBALL_MASK) if mask],
        "ball_features": [name for name, mask in zip(NAMES, BALL_MASK) if mask],
        "feature_content_changed": False, "feature_count": 14,
        "alpha": 100., "unpenalized_coefficient": "b (coefficient of t)",
        "penalty": "100 * sum of squares of all 14 feature coefficients, separately for x/y",
        "objective": "sum ||(truth-CV) - D@coef||^2 + penalty; equal target-row weights; no division by t",
        "scaler_source": "results/zero_origin_v1/zero_origin_full.npz",
        "scaler_source_sha256": file_hash(PREVIOUS / "zero_origin_full.npz"),
        "scaler_rule": "Reuse exact saved mean/std of the 14 raw features; no refit and no design-matrix centering",
        "fixed_mean": source.mean.tolist(), "fixed_scale": source.scale.tolist(),
        "frozen_game_hashes": FROZEN_HASHES,
        "train_target_key_sha256": old_metrics["train_target_key_sha256"],
        "validation_target_key_sha256": old_metrics["validation_target_key_sha256"],
        "train_target_rows": 393686, "validation_target_rows": 82702,
        "new_project_fits": 1, "all_coefficients_jointly_refitted": True,
        "parameter_or_threshold_search": False, "final_holdout_used": False,
        "coordinates": "raw yards; no left/right transform; no clipping",
        "success_rule": {
            "primary_reference": "zero_origin_full",
            "overall_rmse_at_most": old_metrics["scores"]["zero_origin_full"]["coordinate_rmse_yards"],
            "first5_rmse_strictly_below": old_metrics["first5_scores"]["zero_origin_full"]["coordinate_rmse_yards"],
            "short_problem_eliminated_if_first5_at_most": old_metrics["first5_scores"]["constant_velocity"]["coordinate_rmse_yards"],
            "numerical_tolerance": TOLERANCE,
            "game_comparisons": "Describe breadth and all worsened time slices; do not select a threshold afterward",
        },
        "original_result_hashes": preserved,
        "protected_source_hashes": {name: file_hash(BASE / name) for name in [
            "residual_model.py", "zero_origin_model.py", "trajectory.py", "run_baselines.py",
            "run_residual_model.py", "run_zero_origin.py",
        ]},
        "implementation_hashes": {name: file_hash(BASE / name) for name in [
            "route_a_model.py", "run_route_a.py", "test_route_a.py",
        ]},
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "experiment_spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Route-A specification saved BEFORE loading training labels or fitting.", flush=True)

    data_dir = project_data_dir()
    histories = load_target_histories(data_dir, split["dev_train"])
    labels = load_future_labels(data_dir, split["dev_train"])
    train = inference_rows(make_context(histories), labels[FUTURE_KEYS])
    if len(train) != 393686 or set(train.game_id) != split["dev_train"]:
        raise ValueError("Unexpected training rows/games")
    if target_hash(train) != spec["train_target_key_sha256"] or not train[FUTURE_KEYS].equals(labels[FUTURE_KEYS]):
        raise ValueError("Training target key/order mismatch")
    y_train = labels[["x", "y"]].to_numpy(dtype=float) - train[["constant_velocity_x", "constant_velocity_y"]].to_numpy()
    np.testing.assert_allclose(y_train + train[["constant_velocity_x", "constant_velocity_y"]],
                               labels[["x", "y"]], rtol=0, atol=1e-12)

    frozen = pd.read_csv(RESULTS / "validation_predictions.csv")
    previous_predictions = pd.read_csv(PREVIOUS / "validation_predictions.csv")
    if len(frozen) != 82702 or not previous_predictions[FUTURE_KEYS].equals(frozen[FUTURE_KEYS]):
        raise ValueError("Validation target list mismatch")
    if target_hash(frozen) != spec["validation_target_key_sha256"] or set(frozen.game_id) != split["dev_validation"]:
        raise ValueError("Frozen validation hash or games mismatch")
    context_columns = KEYS + BASE_CONTEXT + ["ball_land_x", "ball_land_y"]
    context_variation = frozen.groupby(KEYS)[[col for col in context_columns if col not in KEYS]].nunique(dropna=False)
    if (context_variation > 1).any().any():
        raise ValueError("Inconsistent historical context")
    context = frozen[context_columns].drop_duplicates(KEYS)
    validation = inference_rows(context, frozen[FUTURE_KEYS])
    if not validation[FUTURE_KEYS].equals(frozen[FUTURE_KEYS]):
        raise ValueError("Prediction interface changed validation order")
    forbidden = {"x", "y", "true_x", "true_y", "residual_x", "residual_y"}
    if forbidden.intersection(validation.columns) or forbidden.intersection(train.columns):
        raise AssertionError("Future labels entered prediction features")
    previous_positions = source.predict_positions(validation)
    np.testing.assert_allclose(previous_positions,
                               previous_predictions[["zero_origin_full_x", "zero_origin_full_y"]], atol=1e-10, rtol=0)
    predictions = {
        name: previous_predictions[[name + "_x", name + "_y"]].to_numpy()
        for name in ["constant_velocity", "original_ridge", "zero_origin_full", "zero_origin_no_ball"]
    }

    model = RouteARidge.from_zero_origin(source)
    # Mark the single permitted fit before calling it, to prevent accidental repeated training.
    (OUTPUT / "fit_started.json").write_text(json.dumps({"started_at_utc": datetime.now(timezone.utc).isoformat(),
                                                        "new_project_fits": 1}) + "\n", encoding="utf-8")
    fit_start = time.perf_counter()
    model.fit(train, y_train)
    fit_seconds = time.perf_counter() - fit_start
    path = OUTPUT / "route_a_model.npz"
    model.save(path)
    loaded = RouteARidge.load(path)
    route_positions = loaded.predict_positions(validation)
    predictions["route_a"] = route_positions
    np.testing.assert_array_equal(model.predict_positions(validation), route_positions)
    np.testing.assert_array_equal(loaded.mean, source.mean)
    np.testing.assert_array_equal(loaded.scale, source.scale)
    injected = validation.copy()
    for col in forbidden:
        injected[col] = np.nan
    np.testing.assert_array_equal(loaded.predict_positions(injected), route_positions)
    components = loaded.predict_components(validation)
    np.testing.assert_allclose(components["nonball"] + components["ball"], loaded.predict_residual(validation), atol=1e-12, rtol=0)

    endpoints = validation.drop_duplicates(KEYS).copy()
    at_zero = endpoints.copy()
    at_zero["frame_id"], at_zero["horizon_seconds"] = 0, 0.
    np.testing.assert_array_equal(loaded.predict_residual(at_zero), np.zeros((len(at_zero), 2)))
    np.testing.assert_array_equal(loaded.predict_positions(at_zero), endpoints[["origin_x", "origin_y"]])
    # Numerical derivative is a smoke check of the analytic second-order ball branch, not a scored target.
    near_zero = at_zero.copy()
    near_zero["horizon_seconds"], near_zero["frame_id"] = 1e-8, 1e-7
    near_components = loaded.predict_components(near_zero)
    if np.max(np.abs(near_components["ball"] / 1e-8)) > 1e-5:
        raise AssertionError("Ball branch does not have zero derivative at the origin")
    np.testing.assert_allclose(loaded.predict_residual(near_zero) / 1e-8,
                               loaded.initial_residual_velocity(endpoints), atol=1e-5, rtol=0)
    derivative_old = np.column_stack([np.ones(len(endpoints)),
                                     (features(at_zero, True) - source.mean) / source.scale]) @ source.coef
    derivative_new = loaded.initial_residual_velocity(endpoints)
    derivative_summary = {}
    for name, derivative in [("zero_origin_full", derivative_old), ("route_a", derivative_new)]:
        norm = np.linalg.norm(derivative, axis=1)
        derivative_summary[name] = {"median_initial_correction_speed": float(np.median(norm)),
                                    "p95_initial_correction_speed": float(np.quantile(norm, .95))}
    if not np.isfinite(loaded.predict_positions(train.loc[train.frame_id > 48])).all():
        raise AssertionError("Invalid long-horizon outputs")

    # Public examples: no truth, score or model selection. Use the full raw-history interface.
    example_history = pd.read_csv(data_dir / "test_input.csv")
    example_targets = pd.read_csv(data_dir / "test.csv", dtype={"id": str})
    public_prediction = loaded.predict(example_history, example_targets)
    if len(public_prediction) != 5837 or not public_prediction.id.equals(example_targets.id):
        raise AssertionError("Public example IDs/order changed")
    reverse = loaded.predict(example_history, example_targets.iloc[::-1].reset_index(drop=True))
    np.testing.assert_allclose(reverse[["x", "y"]].to_numpy()[::-1], public_prediction[["x", "y"]], atol=1e-12, rtol=0)
    try:
        loaded.predict(example_history, example_targets.assign(x=0., y=0.))
    except ValueError:
        pass
    else:
        raise AssertionError("Future labels should be rejected by the high-level target-key interface")
    if not np.isfinite(route_positions).all() or not np.isfinite(public_prediction[["x", "y"]]).all().all():
        raise AssertionError("Non-finite model output")
    truth = frozen[["x", "y"]].to_numpy(dtype=float)
    np.testing.assert_allclose(truth, previous_predictions[["true_x", "true_y"]], atol=1e-12, rtol=0)
    scores = {name: coordinate_rmse(truth, position) for name, position in predictions.items()}
    for name in old_metrics["scores"]:
        if not np.isclose(scores[name]["coordinate_rmse_yards"], old_metrics["scores"][name]["coordinate_rmse_yards"], atol=1e-12, rtol=0):
            raise AssertionError("Prior score changed")

    diagnostics = validation[FUTURE_KEYS].copy()
    diagnostics["horizon_bin"] = pd.cut(validation.frame_id, [0, 5, 10, 20, np.inf],
                                        labels=["01-05", "06-10", "11-20", "21+"]).astype(str)
    short_mask = validation.frame_id.to_numpy() <= 5
    tables = {
        "by_horizon": evaluate_groups(diagnostics, truth, predictions, ["horizon_bin"]),
        "by_frame": evaluate_groups(diagnostics, truth, predictions, ["frame_id"]),
        "by_game": evaluate_groups(diagnostics, truth, predictions, ["game_id"]),
        "by_game_first5": evaluate_groups(diagnostics.loc[short_mask].reset_index(drop=True), truth[short_mask],
                                          {n: p[short_mask] for n, p in predictions.items()}, ["game_id"]),
    }
    for name, table in tables.items():
        table.to_csv(OUTPUT / (name + ".csv"), index=False)
    short_scores = {name: coordinate_rmse(truth[short_mask], pos[short_mask]) for name, pos in predictions.items()}
    boundaries = {}
    for name, pos in predictions.items():
        outside = (pos[:, 0] < 0) | (pos[:, 0] > 120) | (pos[:, 1] < 0) | (pos[:, 1] > 160 / 3)
        boundaries[name] = {"outside_field_rows": int(outside.sum()), "clipped_rows": 0}
    old_rmse = scores["zero_origin_full"]["coordinate_rmse_yards"]
    route_rmse = scores["route_a"]["coordinate_rmse_yards"]
    old_short = short_scores["zero_origin_full"]["coordinate_rmse_yards"]
    route_short = short_scores["route_a"]["coordinate_rmse_yards"]
    primary_success = route_rmse <= old_rmse + TOLERANCE and route_short < old_short - TOLERANCE
    short_solved = route_short <= short_scores["constant_velocity"]["coordinate_rmse_yards"] + TOLERANCE
    report = {
        "scores": scores, "first5_scores": short_scores,
        "by_game_comparison": {ref: pair_summary(tables["by_game"], "route_a", ref)
                               for ref in ["zero_origin_full", "constant_velocity", "original_ridge"]},
        "by_game_first5_comparison": {ref: pair_summary(tables["by_game_first5"], "route_a", ref)
                                      for ref in ["zero_origin_full", "constant_velocity", "original_ridge"]},
        "decision": {"primary_success": bool(primary_success), "first5_at_least_as_good_as_cv": bool(short_solved),
                     "overall_rmse_change_vs_current": route_rmse - old_rmse,
                     "first5_rmse_change_vs_current": route_short - old_short,
                     "automatic_followup_search": False},
        "initial_residual_velocity_yards_per_second": derivative_summary,
        "boundaries": boundaries, "fit_rows": len(train), "validation_rows": len(validation),
        "train_target_key_sha256": target_hash(train), "validation_target_key_sha256": target_hash(validation),
        "train_max_future_frame": int(train.frame_id.max()), "validation_max_future_frame": int(validation.frame_id.max()),
        "fit_seconds": fit_seconds, "new_project_fit_calls": 1, "final_holdout_fitted_or_scored": False,
        "checks": {
            "feature_groups_9_nonball_5_ball": True, "frozen_scaler_exactly_reused": True,
            "labels_absent_from_inference_rows": True, "label_injection_invariant": True,
            "saved_reload_identical": True, "zero_origin_exact": True, "ball_initial_derivative_zero": True,
            "total_initial_derivative_verified": True, "nonball_first_order_ability_preserved": True,
            "94_frame_training_inputs_finite": True, "retained_training_rows_after_frame48": int((train.frame_id > 48).sum()),
            "public_example_rows": len(public_prediction), "public_example_scored": False,
            "public_example_id_and_reverse_order_passed": True, "high_level_interface_rejects_labels": True,
            "all_validation_outputs_finite": True,
        },
    }
    output = validation[FUTURE_KEYS].copy()
    output["true_x"], output["true_y"] = truth[:, 0], truth[:, 1]
    for name, pos in predictions.items():
        output[name + "_x"], output[name + "_y"] = pos[:, 0], pos[:, 1]
    output.to_csv(OUTPUT / "validation_predictions.csv", index=False)
    for name, expected in preserved.items():
        if file_hash(RESULTS / name) != expected:
            raise AssertionError(f"Protected experiment artifact changed: {name}")
    for name, expected in spec["protected_source_hashes"].items():
        if file_hash(BASE / name) != expected:
            raise AssertionError("Protected source changed")
    report["original_models_results_and_sources_unchanged"] = True
    report["model_sha256"] = file_hash(path)
    report["prediction_file_sha256"] = file_hash(OUTPUT / "validation_predictions.csv")
    report["total_seconds"] = time.perf_counter() - started
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("By horizon:\n" + tables["by_horizon"].to_string(index=False))


if __name__ == "__main__":
    main()
