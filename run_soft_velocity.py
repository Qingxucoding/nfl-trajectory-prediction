"""Single pre-registered soft-initial-velocity experiment on the frozen split."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from residual_model import FUTURE_KEYS, KEYS
from run_baselines import project_data_dir, sha256_game_ids
from run_residual_model import load_target_histories, load_future_labels, coordinate_rmse
from run_zero_origin import FROZEN_HASHES, evaluate_groups, pair_summary, file_hash, target_hash
from soft_velocity_model import NAMES, SoftVelocityRidge
from zero_origin_model import BASE_CONTEXT, ZeroOriginRidge, features, make_context, inference_rows


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
SOURCE = RESULTS / "zero_origin_v1"
OUTPUT = RESULTS / "soft_velocity_v1"
TOL = 1e-10


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def array_hash(array: np.ndarray) -> str:
    canonical = np.ascontiguousarray(array, dtype="<f8")
    return hashlib.sha256(memoryview(canonical).cast("B")).hexdigest()


def speed_statistics(C: np.ndarray, beta: np.ndarray) -> dict:
    values = C @ beta
    norms = np.linalg.norm(values, axis=1)
    return {
        "contexts": len(C), "mean_speed_squared": float(np.mean(np.sum(values ** 2, axis=1))),
        "rms_vector_speed": float(np.sqrt(np.mean(np.sum(values ** 2, axis=1)))),
        "median_vector_speed": float(np.median(norms)), "p95_vector_speed": float(np.quantile(norms, .95)),
    }


def main() -> None:
    started = time.perf_counter()
    if (OUTPUT / "fit_started.json").exists() or (OUTPUT / "metrics.json").exists():
        raise FileExistsError("This single experiment has already started fitting; do not silently refit")
    protected_results = {
        str(path.relative_to(RESULTS)): file_hash(path)
        for path in RESULTS.rglob("*") if path.is_file() and OUTPUT not in path.parents
    }
    source = ZeroOriginRidge.load(SOURCE / "zero_origin_full.npz")
    if not source.include_ball or source.alpha != 100.:
        raise ValueError("Expected the fixed complete zero-origin Ridge model")
    source_metrics = json.loads((SOURCE / "metrics.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(RESULTS / "split_manifest.csv")
    if len(manifest) != 272 or not manifest.game_id.is_unique or not manifest.permutation_order.is_unique:
        raise ValueError("Invalid split manifest")
    split = {name: set(manifest.loc[manifest.split == name, "game_id"]) for name in FROZEN_HASHES}
    if [len(split[name]) for name in FROZEN_HASHES] != [190, 41, 41]:
        raise ValueError("Frozen split sizes changed")
    for name, ids in split.items():
        if sha256_game_ids(ids) != FROZEN_HASHES[name]:
            raise ValueError(f"Frozen game IDs changed: {name}")
    data_dir = project_data_dir()
    # Freeze bytes of original weekly sources without selecting, scoring or fitting holdout rows.
    raw_hashes = {str(path.relative_to(data_dir)): file_hash(path) for path in sorted((data_dir / "train").glob("*.csv"))}
    if len(raw_hashes) != 36:
        raise ValueError("Expected 36 weekly train source files")
    spec = {
        "experiment": "soft_velocity_v1", "client_date": "2026-11-22",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "formula": "r_hat(t)=t*[1,Z(phi(t))]@beta; final_position=CV+r_hat",
        "Y": "true future coordinate minus same-frame CV, two columns x/y",
        "D": "t[:,None]*[1,Z(phi(t))], exactly the saved complete model basis",
        "C": "[1,Z(phi_s(0))], once per unique train game/play/player history endpoint",
        "C_construction": "Set raw t=0, t^2=0, t*ball=0 before reusing saved feature means/scales",
        "N": 393686, "M": 32205, "validation_rows": 82702,
        "alpha": 100., "lambda": .1, "tau_seconds": 1.,
        "mean_objective": "||Y-D beta||_F^2/N + 100*||W||_F^2/N + 0.1*1s^2*||C beta||_F^2/M",
        "normal_equation": "[D^T D + 100 P + 0.1*1s^2*(N/M)*C^T C] beta = D^T Y",
        "P": "diag(0,1,...,1); ordinary L2 excludes b, soft velocity term includes all of C beta",
        "coordinate_factor": "No factor 1/2 in training objective; evaluation is sqrt(SSE/(2N))",
        "row_weights": "data term equal future target rows; soft term equal unique target-player sequences",
        "target_divided_by_time": False, "new_project_fit_calls": 1,
        "strength_or_threshold_search": False,
        "feature_names": NAMES, "feature_definitions_changed": False,
        "scaler_source": "results/zero_origin_v1/zero_origin_full.npz",
        "scaler_source_sha256": file_hash(SOURCE / "zero_origin_full.npz"),
        "scaler_mean": source.mean.tolist(), "scaler_scale": source.scale.tolist(),
        "scaler_refitted": False, "raw_weekly_source_hashes": raw_hashes,
        "frozen_game_hashes": FROZEN_HASHES,
        "train_target_key_sha256": source_metrics["train_target_key_sha256"],
        "validation_target_key_sha256": source_metrics["validation_target_key_sha256"],
        "coordinate_policy": "original yards; no play rotation; no clipping",
        "holdout_used_to_fit_or_score": False,
        "acceptance": {
            "main_reference": "zero_origin_full", "overall_rmse_at_most": 1.2568906492796013,
            "first5_rmse_strictly_below": .2824532994218363,
            "short_degradation_eliminated_at_most": .22930278639280224,
            "tolerance": TOL, "mechanism": "training mean ||C beta||^2 should not increase",
            "stop_after_one_fit": True,
        },
        "protected_result_hashes": protected_results,
        "protected_source_hashes": {name: file_hash(BASE / name) for name in [
            "residual_model.py", "zero_origin_model.py", "trajectory.py", "run_baselines.py",
            "run_residual_model.py", "run_zero_origin.py", "route_a_model.py", "run_route_a.py"
        ]},
        "implementation_hashes": {name: file_hash(BASE / name) for name in [
            "soft_velocity_model.py", "run_soft_velocity.py", "test_soft_velocity.py"
        ]},
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_json(OUTPUT / "experiment_spec.json", spec)
    print("Definition, source bytes, frozen game lists and scaler saved BEFORE loading fit labels.", flush=True)

    histories = load_target_histories(data_dir, split["dev_train"])
    context = make_context(histories)
    del histories
    labels = load_future_labels(data_dir, split["dev_train"])
    train = inference_rows(context, labels[FUTURE_KEYS])
    if len(train) != spec["N"] or len(context) != spec["M"] or context.duplicated(KEYS).any():
        raise ValueError("N/M or unique endpoint counts changed")
    if set(train.game_id) != split["dev_train"] or set(context.game_id) != split["dev_train"]:
        raise ValueError("Non-training game in D or C")
    if not train[FUTURE_KEYS].equals(labels[FUTURE_KEYS]) or target_hash(train) != spec["train_target_key_sha256"]:
        raise ValueError("Frozen training targets/order mismatch")
    target_truth = labels[["x", "y"]].to_numpy(dtype=float)
    baseline_train = train[["constant_velocity_x", "constant_velocity_y"]].to_numpy(dtype=float)
    Y = target_truth - baseline_train
    np.testing.assert_allclose(baseline_train + Y, target_truth, rtol=0, atol=1e-12)

    model = SoftVelocityRidge.from_complete_model(source)
    D, C = model._design(train), model.origin_design(context)
    np.testing.assert_array_equal(D, source._design(train))
    np.testing.assert_allclose(model.mean, features(train, True).mean(axis=0), rtol=0, atol=1e-12)
    sigma = features(train, True).std(axis=0)
    np.testing.assert_allclose(model.scale, np.where(sigma > 1e-12, sigma, 1.), rtol=0, atol=1e-12)
    if D.shape != (393686, 15) or Y.shape != (393686, 2) or C.shape != (32205, 15):
        raise ValueError("Wrong D/Y/C shapes")
    if not np.array_equal(C[:, 0], np.ones(len(C))):
        raise AssertionError("C must include the derivative of the unpenalized time base b")
    zero_context = context.copy()
    zero_context["frame_id"], zero_context["horizon_seconds"] = 0, 0.
    np.testing.assert_array_equal(C[:, 1:], (features(zero_context, True) - source.mean) / source.scale)
    for name in ["horizon_seconds", "horizon_seconds_squared", "horizon_x_ball_relative_x", "horizon_x_ball_relative_y"]:
        j = NAMES.index(name)
        np.testing.assert_array_equal(C[:, j+1], np.repeat(-source.mean[j] / source.scale[j], len(C)))
    probe = zero_context.head(32).copy()
    probe["horizon_seconds"], probe["frame_id"] = 1e-8, 1e-7
    np.testing.assert_allclose(source.predict_residual(probe) / 1e-8, (C @ source.coef)[:32], rtol=0, atol=1e-5)
    terms = model.normal_terms(D, Y, C)
    A0 = terms["data_gram"] + terms["ridge_penalty"]
    old_equation_residual = float(np.linalg.norm(A0 @ source.coef - terms["rhs"]) / np.linalg.norm(terms["rhs"]))
    if old_equation_residual > 1e-10:
        raise AssertionError("lambda=0 does not recover the saved complete Ridge normal equations")
    if np.linalg.eigvalsh(terms["velocity_penalty"]).min() < -1e-7:
        raise AssertionError("Velocity regularizer is not positive semidefinite")
    np.linalg.cholesky(terms["system"])
    np.testing.assert_allclose(terms["system"], terms["system"].T, rtol=1e-13, atol=1e-8)
    old_objective = model.objective_terms(D, Y, C, source.coef)
    augmented_value = (np.sum((Y - D @ source.coef)**2)
                       + 100*np.sum(source.coef[1:]**2)
                       + terms["velocity_sum_loss_multiplier"]*np.sum((C @ source.coef)**2)) / len(D)
    if not np.isclose(augmented_value, old_objective["total_objective"], rtol=0, atol=1e-12):
        raise AssertionError("Mean-loss and sum-loss normalizations differ")

    prepared = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "D_shape": list(D.shape), "Y_shape": list(Y.shape), "C_shape": list(C.shape),
        "D_sha256_float64_le": array_hash(D), "Y_sha256_float64_le": array_hash(Y),
        "C_sha256_float64_le": array_hash(C), "D_type": str(D.dtype),
        "train_target_key_sha256": target_hash(train),
        "endpoint_key_sha256": hashlib.sha256(context[KEYS].to_csv(index=False).encode("ascii")).hexdigest(),
        "unique_train_endpoints": len(context), "endpoint_rows_are_not_repeated_by_future_horizon": True,
        "old_model_objective_under_new_penalty": old_objective,
        "lambda_zero_saved_model_relative_equation_residual": old_equation_residual,
        "soft_normal_matrix_coefficient": terms["velocity_sum_loss_multiplier"],
        "pre_fit_system_condition": float(np.linalg.cond(terms["system"])),
        "pre_fit_min_eigenvalue": float(np.linalg.eigvalsh(terms["system"]).min()),
        "Y_sign_and_reconstruction": True, "D_equals_old_design_exactly": True,
        "raw_time_zero_then_standardize_C": True, "analytic_derivative_checked": True,
        "normalized_and_sum_objective_agree": True, "finite_and_SPD_checks": True,
    }
    save_json(OUTPUT / "prepared_data_audit.json", prepared)
    np.savez_compressed(OUTPUT / "normal_equation_matrices.npz", data_gram=terms["data_gram"],
                        ridge_penalty=terms["ridge_penalty"], velocity_penalty=terms["velocity_penalty"],
                        system=terms["system"], rhs=terms["rhs"], endpoint_gram=C.T @ C,
                        old_coefficients=source.coef)
    context[KEYS].to_csv(OUTPUT / "penalty_endpoint_keys.csv", index=False)
    print("D/Y/C frozen and pre-fit math/finite/SPD checks passed; making the single fit.", flush=True)
    save_json(OUTPUT / "fit_started.json", {"started_at_utc": datetime.now(timezone.utc).isoformat(),
                                          "fit_calls_authorized": 1,
                                          "prepared_data_sha256": file_hash(OUTPUT / "prepared_data_audit.json")})
    fit_started = time.perf_counter()
    model.fit_prepared(D, Y, C)
    fit_seconds = time.perf_counter() - fit_started
    new_objective = model.objective_terms(D, Y, C, model.coef)
    if new_objective["total_objective"] > old_objective["total_objective"] + TOL:
        raise AssertionError("New optimizer did not lower its fixed total training objective")
    if new_objective["mean_endpoint_initial_speed_squared"] > old_objective["mean_endpoint_initial_speed_squared"] + TOL:
        raise AssertionError("The training endpoint mean-square speed correction increased")
    if new_objective["original_objective"] < old_objective["original_objective"] - TOL:
        raise AssertionError("Original Ridge optimum was unexpectedly beaten under the unchanged original objective")
    post_audit = {"old_model_terms": old_objective, "soft_model_terms": new_objective,
                  "fit_numeric_checks": model.fit_diagnostics,
                  "new_total_objective_not_increased": True, "endpoint_mean_square_not_increased": True,
                  "old_original_objective_remains_minimal": True}
    save_json(OUTPUT / "post_fit_math_audit.json", post_audit)
    model_path = OUTPUT / "soft_velocity_model.npz"
    model.save(model_path)
    loaded = SoftVelocityRidge.load(model_path)
    np.testing.assert_array_equal(loaded.mean, source.mean)
    np.testing.assert_array_equal(loaded.scale, source.scale)

    frozen = pd.read_csv(RESULTS / "validation_predictions.csv")
    prior = pd.read_csv(RESULTS / "route_a_v1" / "validation_predictions.csv")
    if len(frozen) != 82702 or not frozen[FUTURE_KEYS].equals(prior[FUTURE_KEYS]):
        raise ValueError("Reference models have different validation keys")
    if target_hash(frozen) != spec["validation_target_key_sha256"] or set(frozen.game_id) != split["dev_validation"]:
        raise ValueError("Frozen validation IDs or order changed")
    context_columns = KEYS + BASE_CONTEXT + ["ball_land_x", "ball_land_y"]
    if (frozen.groupby(KEYS)[[c for c in context_columns if c not in KEYS]].nunique(dropna=False) > 1).any().any():
        raise ValueError("Validation context varies within a sequence")
    val_context = frozen[context_columns].drop_duplicates(KEYS)
    validation = inference_rows(val_context, frozen[FUTURE_KEYS])
    if not validation[FUTURE_KEYS].equals(frozen[FUTURE_KEYS]):
        raise ValueError("Inference changed target order")
    forbidden = {"x", "y", "true_x", "true_y", "residual_x", "residual_y"}
    if forbidden.intersection(validation.columns):
        raise AssertionError("Future labels entered inference")
    positions = loaded.predict_positions(validation)
    np.testing.assert_array_equal(positions, model.predict_positions(validation))
    injected = validation.copy()
    for name in forbidden:
        injected[name] = np.nan
    np.testing.assert_array_equal(positions, loaded.predict_positions(injected))
    z = validation.copy()
    z["frame_id"], z["horizon_seconds"] = 0, 0.
    np.testing.assert_array_equal(loaded.predict_residual(z), np.zeros((len(z), 2)))
    np.testing.assert_array_equal(loaded.predict_positions(z), z[["origin_x", "origin_y"]])
    near = val_context.head(32).copy()
    near["frame_id"], near["horizon_seconds"] = 1e-7, 1e-8
    np.testing.assert_allclose(loaded.predict_residual(near)/1e-8,
                               loaded.initial_residual_velocity(val_context)[:32], rtol=0, atol=1e-5)
    if not np.isfinite(loaded.predict_positions(train.loc[train.frame_id > 48])).all():
        raise AssertionError("Invalid long-horizon predictions")
    public_history = pd.read_csv(data_dir / "test_input.csv")
    public_keys = pd.read_csv(data_dir / "test.csv", dtype={"id": str})
    public_predictions = loaded.predict(public_history, public_keys)
    if len(public_predictions) != 5837 or not public_predictions.id.equals(public_keys.id):
        raise AssertionError("Public example row coverage or order changed")
    reversed_output = loaded.predict(public_history, public_keys.iloc[::-1].reset_index(drop=True))
    np.testing.assert_allclose(reversed_output[["x", "y"]].to_numpy()[::-1], public_predictions[["x", "y"]],
                               atol=1e-12, rtol=0)
    try:
        loaded.predict(public_history, public_keys.assign(x=0., y=0.))
    except ValueError:
        pass
    else:
        raise AssertionError("High-level inference accepted future coordinates")
    if not np.isfinite(positions).all() or not np.isfinite(public_predictions[["x", "y"]]).all().all():
        raise AssertionError("Non-finite inference output")

    references = ["constant_velocity", "original_ridge", "zero_origin_full", "zero_origin_no_ball", "route_a"]
    predictions = {name: prior[[name+"_x", name+"_y"]].to_numpy() for name in references}
    predictions["soft_velocity"] = positions
    np.testing.assert_allclose(source.predict_positions(validation), predictions["zero_origin_full"], atol=1e-10, rtol=0)
    truth = frozen[["x", "y"]].to_numpy(dtype=float)
    np.testing.assert_allclose(truth, prior[["true_x", "true_y"]], atol=1e-12, rtol=0)
    scores = {name: coordinate_rmse(truth, pos) for name, pos in predictions.items()}
    short = validation.frame_id.to_numpy() <= 5
    short_scores = {name: coordinate_rmse(truth[short], pos[short]) for name, pos in predictions.items()}
    rows = validation[FUTURE_KEYS].copy()
    rows["horizon_bin"] = pd.cut(rows.frame_id, [0, 5, 10, 20, np.inf],
                                 labels=["01-05", "06-10", "11-20", "21+"]).astype(str)
    tables = {
        "by_horizon": evaluate_groups(rows, truth, predictions, ["horizon_bin"]),
        "by_frame": evaluate_groups(rows, truth, predictions, ["frame_id"]),
        "by_game": evaluate_groups(rows, truth, predictions, ["game_id"]),
        "by_game_first5": evaluate_groups(rows.loc[short].reset_index(drop=True), truth[short],
                                          {name: p[short] for name, p in predictions.items()}, ["game_id"]),
    }
    for name, table in tables.items():
        table.to_csv(OUTPUT / (name+".csv"), index=False)
    Cv = loaded.origin_design(val_context)
    mechanism = {
        "train_old": speed_statistics(C, source.coef), "train_soft": speed_statistics(C, loaded.coef),
        "validation_old": speed_statistics(Cv, source.coef), "validation_soft": speed_statistics(Cv, loaded.coef),
        "note": "Only the train endpoint mean square is directly penalized; validation decrease is an observation, not a constraint.",
    }
    boundaries = {}
    for name, pos in predictions.items():
        outside = (pos[:, 0]<0)|(pos[:, 0]>120)|(pos[:, 1]<0)|(pos[:, 1]>160/3)
        boundaries[name] = {"outside_field_rows": int(outside.sum()), "clipped_rows": 0}
    current = scores["zero_origin_full"]["coordinate_rmse_yards"]
    score = scores["soft_velocity"]["coordinate_rmse_yards"]
    current_short = short_scores["zero_origin_full"]["coordinate_rmse_yards"]
    new_short = short_scores["soft_velocity"]["coordinate_rmse_yards"]
    metrics = {
        "scores": scores, "first5_scores": short_scores,
        "mechanism": mechanism, "training_objective_audit": post_audit,
        "by_game_comparison": {name: pair_summary(tables["by_game"], "soft_velocity", name)
                               for name in ["zero_origin_full", "constant_velocity", "route_a"]},
        "by_game_first5_comparison": {name: pair_summary(tables["by_game_first5"], "soft_velocity", name)
                                      for name in ["zero_origin_full", "constant_velocity", "route_a"]},
        "decision": {"primary_success": bool(score <= current+TOL and new_short < current_short-TOL),
                     "short_degradation_eliminated": bool(new_short <= short_scores["constant_velocity"]["coordinate_rmse_yards"]+TOL),
                     "overall_rmse_change_vs_complete": score-current,
                     "first5_rmse_change_vs_complete": new_short-current_short,
                     "no_automatic_strength_search": True},
        "boundaries": boundaries, "fit_rows": len(D), "penalty_endpoints": len(C),
        "validation_rows": len(validation), "fit_seconds": fit_seconds, "new_project_fit_calls": 1,
        "train_max_frame": int(train.frame_id.max()), "validation_max_frame": int(validation.frame_id.max()),
        "final_holdout_used_to_fit_or_score": False,
        "checks": {
            "D_identical_to_complete_basis": True, "Y_true_minus_CV": True,
            "C_unique_train_endpoints_only": True, "C_raw_time_zero_before_scaling": True,
            "saved_scaler_exactly_reused": True, "lambda_zero_normal_equation_verified_without_refit": True,
            "normalization_and_PSD_SPD_checked": True, "numerical_solve_and_objective_checks_passed": True,
            "labels_absent_from_inference": True, "label_injection_invariant": True,
            "saved_reload_identical": True, "origin_position_constraint_exact": True,
            "analytic_derivative_checked": True, "all_outputs_finite": True,
            "retained_train_rows_after48": int((train.frame_id>48).sum()),
            "public_example_rows": 5837, "public_example_id_order_and_reverse_order_checked": True,
            "public_example_scored": False, "high_level_label_rejection_passed": True,
        },
    }
    output = validation[FUTURE_KEYS].copy()
    output["true_x"], output["true_y"] = truth[:, 0], truth[:, 1]
    for name, pos in predictions.items():
        output[name+"_x"], output[name+"_y"] = pos[:, 0], pos[:, 1]
    output.to_csv(OUTPUT / "validation_predictions.csv", index=False)
    for name, expected in protected_results.items():
        if file_hash(RESULTS / name) != expected:
            raise AssertionError(f"Protected old result changed: {name}")
    for name, expected in spec["protected_source_hashes"].items():
        if file_hash(BASE / name) != expected:
            raise AssertionError("Protected old source changed")
    metrics["old_sources_models_and_results_unchanged"] = True
    metrics["model_sha256"] = file_hash(model_path)
    metrics["prediction_sha256"] = file_hash(OUTPUT / "validation_predictions.csv")
    metrics["total_seconds"] = time.perf_counter()-started
    save_json(OUTPUT / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("By horizon:\n"+tables["by_horizon"].to_string(index=False))


if __name__ == "__main__":
    main()
