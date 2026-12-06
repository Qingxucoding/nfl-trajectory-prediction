"""Load-only evaluation of a pre-frozen candidate and pre-specified controls.

No model fitting API is called. Both development validation and final holdout
predictions are freshly generated from historical inputs and future target keys.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from residual_model import FUTURE_KEYS, KEYS, StandardizedRidgeResidual
from route_a_model import RouteARidge
from soft_velocity_model import SoftVelocityRidge
from trajectory import constant_velocity_coordinates
from zero_origin_model import BASE_CONTEXT, ZeroOriginRidge, inference_rows, make_context


ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "final_v1"
CANDIDATE = "soft_velocity"
METHODS = ["position_hold", "constant_velocity", "original_ridge", "zero_origin_full",
           "zero_origin_no_ball", "route_a", CANDIDATE]
READ_COLUMNS = [*FUTURE_KEYS, "player_to_predict", "num_frames_output", "play_direction",
                "player_role", "x", "y", "s", "dir", "ball_land_x", "ball_land_y"]
FORBIDDEN = {"x", "y", "true_x", "true_y", "residual_x", "residual_y"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def frame_digest(frame: pd.DataFrame, columns: list[str]) -> str:
    return hashlib.sha256(frame[columns].to_csv(index=False).encode("utf-8")).hexdigest()


def notebook_source_digest(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    payload = [{"cell_type": cell["cell_type"], "source": "".join(cell["source"])
                if isinstance(cell["source"], list) else cell["source"]} for cell in notebook["cells"]]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def verify_freeze(check_data: bool = True) -> dict:
    path = FINAL / "freeze_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["candidate"] != CANDIDATE or manifest["method_order"] != METHODS:
        raise ValueError("The pre-frozen candidate or control set changed")
    if manifest["training_policy"]["refit_before_holdout"]:
        raise ValueError("This final version must load the existing 190-game model")
    for relative, expected in manifest["frozen_files"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Frozen source/model/evidence changed: {relative}")
    if notebook_source_digest(ROOT / manifest["notebook"]) != manifest["notebook_source_sha256"]:
        raise ValueError("The frozen Notebook source changed")
    if check_data:
        data = (ROOT / manifest["data_dir_relative"]).resolve()
        for relative, expected in manifest["raw_data_sha256"].items():
            if digest(data / relative) != expected:
                raise ValueError(f"Frozen raw input changed: {relative}")
    split = pd.read_csv(FINAL / "split_manifest.csv")
    if len(split) != 272 or not split.game_id.is_unique:
        raise ValueError("Invalid frozen split")
    for label, expected in manifest["game_ids_sha256"].items():
        ids = sorted(split.loc[split.split == label, "game_id"].astype("int64").tolist())
        value = hashlib.sha256(("\n".join(map(str, ids))+"\n").encode("ascii")).hexdigest()
        if value != expected:
            raise ValueError(f"Frozen game list differs: {label}")
    return manifest


def frozen_models(manifest: dict) -> dict:
    loaders = {"original_ridge": StandardizedRidgeResidual, "zero_origin_full": ZeroOriginRidge,
               "zero_origin_no_ball": ZeroOriginRidge, "route_a": RouteARidge, CANDIDATE: SoftVelocityRidge}
    models = {name: loaders[name].load(ROOT / manifest["models"][name]["snapshot"])
              for name in loaders}
    candidate = models[CANDIDATE]
    if candidate.alpha != 100. or candidate.strength != .1 or candidate.tau_seconds != 1.:
        raise ValueError("Frozen candidate parameter mismatch")
    np.testing.assert_array_equal(candidate.mean, models["zero_origin_full"].mean)
    np.testing.assert_array_equal(candidate.scale, models["zero_origin_full"].scale)
    return models


def score(truth: np.ndarray, prediction: np.ndarray) -> dict:
    truth, prediction = np.asarray(truth, dtype=float), np.asarray(prediction, dtype=float)
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != 2 or not len(truth):
        raise ValueError("Expected matching nonempty (N,2) arrays")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Non-finite truth or prediction")
    error = prediction-truth
    rmse = float(np.sqrt(np.sum(error**2)/(2*len(truth))))
    independent = float(np.sqrt(np.mean(error.ravel()**2)))
    if not np.isclose(rmse, independent, rtol=0, atol=1e-12):
        raise AssertionError("Coordinate RMSE implementations disagree")
    return {"rows": len(truth), "coordinate_rmse_yards": rmse,
            "x_rmse_yards": float(np.sqrt(np.mean(error[:, 0]**2))),
            "y_rmse_yards": float(np.sqrt(np.mean(error[:, 1]**2))),
            "mean_euclidean_error_yards": float(np.mean(np.linalg.norm(error, axis=1)))}


def _read_subset(data: Path, prefix: str, game_ids: set[int], columns: list[str]) -> pd.DataFrame:
    pieces = []
    for week in range(1, 19):
        path = data / "train" / f"{prefix}_2023_w{week:02d}.csv"
        for chunk in pd.read_csv(path, usecols=columns, chunksize=100_000):
            selected = chunk.game_id.isin(game_ids)
            if prefix == "input":
                selected &= chunk.player_to_predict
            if selected.any():
                pieces.append(chunk.loc[selected].copy())
    if not pieces:
        raise ValueError("No requested split rows")
    return pd.concat(pieces, ignore_index=True)


def _predict(models: dict, full: pd.DataFrame, no_ball: pd.DataFrame) -> dict[str, np.ndarray]:
    if FORBIDDEN.intersection(full.columns) or FORBIDDEN.intersection(no_ball.columns):
        raise AssertionError("Future labels entered model input")
    predictions = {
        "position_hold": full[["origin_x", "origin_y"]].to_numpy(dtype=float),
        "constant_velocity": full[["constant_velocity_x", "constant_velocity_y"]].to_numpy(dtype=float),
    }
    for name, model in models.items():
        predictions[name] = model.predict_positions(no_ball if name == "zero_origin_no_ball" else full)
    if set(predictions) != set(METHODS):
        raise AssertionError("Wrong frozen comparison set")
    for name, prediction in predictions.items():
        if prediction.shape != (len(full), 2) or not np.isfinite(prediction).all():
            raise AssertionError(f"Invalid prediction coverage/numbers: {name}")
    return {name: predictions[name] for name in METHODS}


def _group_table(rows: pd.DataFrame, truth: np.ndarray, predictions: dict, columns: list[str]) -> pd.DataFrame:
    output = []
    for key, indices in rows.groupby(columns, sort=True, dropna=False).indices.items():
        values = key if isinstance(key, tuple) else (key,)
        record = dict(zip(columns, values))
        record["rows"] = len(indices)
        for name, prediction in predictions.items():
            record[name+"_rmse"] = score(truth[indices], prediction[indices])["coordinate_rmse_yards"]
        output.append(record)
    return pd.DataFrame(output)


def evaluate_split(label: str, manifest: dict | None = None) -> dict:
    """Regenerate predictions on every run; first holdout scoring happens only after freeze."""
    if label not in ["dev_validation", "final_holdout"]:
        raise ValueError("Only fixed development validation and final holdout can be scored")
    manifest = verify_freeze(False) if manifest is None else manifest
    # Re-verify even if the caller passes a previously loaded dictionary.
    current = verify_freeze(False)
    if manifest != current:
        raise ValueError("Passed freeze manifest differs from the immutable current manifest")
    freeze_hash = digest(FINAL / "freeze_manifest.json")
    models = frozen_models(manifest)
    split = pd.read_csv(FINAL / "split_manifest.csv")
    ids = set(split.loc[split.split == label, "game_id"])
    directory = FINAL / label
    directory.mkdir(parents=True, exist_ok=True)
    first_path = directory / "first_evaluation.json"
    existing = json.loads(first_path.read_text(encoding="utf-8")) if first_path.exists() else None
    if existing and existing["freeze_sha256"] != freeze_hash:
        raise ValueError("An evaluation already exists under a different model/data freeze")
    if (directory / "evaluation_started.json").exists() and not existing:
        # An incomplete attempt can be resumed, never relabeled as a new independent holdout.
        started = json.loads((directory / "evaluation_started.json").read_text(encoding="utf-8"))
        if started["freeze_sha256"] != freeze_hash:
            raise ValueError("Incomplete evaluation belongs to a different freeze")
    elif not existing:
        dump(directory / "evaluation_started.json", {"started_at_utc": now(), "freeze_sha256": freeze_hash,
                                                      "label": label, "candidate_already_locked": CANDIDATE})

    data = (ROOT / manifest["data_dir_relative"]).resolve()
    history = _read_subset(data, "input", ids, READ_COLUMNS)
    context = make_context(history, True)
    if set(context.game_id) != ids:
        raise AssertionError("Historical target coverage differs from frozen games")
    # Only target IDs are loaded at this point. Future coordinates are read AFTER predictions.
    keys = _read_subset(data, "output", ids, FUTURE_KEYS)
    rows = inference_rows(context, keys, True)
    no_ball = inference_rows(context.drop(columns=["ball_land_x", "ball_land_y"]), keys, False)
    if not rows[FUTURE_KEYS].equals(keys) or not no_ball[FUTURE_KEYS].equals(keys):
        raise AssertionError("Models do not share exactly the same target order")
    expected = manifest["expected_split_counts"][label]
    if len(rows) != expected["target_rows"] or len(context) != expected["target_sequences"]:
        raise AssertionError("Target row or sequence count mismatch")
    if len(rows[["game_id", "play_id"]].drop_duplicates()) != expected["plays"]:
        raise AssertionError("Play count mismatch")

    predictions = _predict(models, rows, no_ball)
    # Independent scalar-form CV reconstruction verifies direction/time without fitting.
    t = rows.frame_id.to_numpy(dtype=float)/10.
    angle = np.deg2rad(rows.dir.to_numpy(dtype=float))
    manual_cv = np.column_stack([rows.origin_x.to_numpy()+rows.s.to_numpy()*np.sin(angle)*t,
                                 rows.origin_y.to_numpy()+rows.s.to_numpy()*np.cos(angle)*t])
    np.testing.assert_allclose(manual_cv, predictions["constant_velocity"], rtol=0, atol=1e-12)
    candidate = models[CANDIDATE]
    injected = rows.copy()
    for name in FORBIDDEN:
        injected[name] = np.nan
    np.testing.assert_array_equal(candidate.predict_positions(injected), predictions[CANDIDATE])
    zero = context.copy()
    zero["frame_id"], zero["horizon_seconds"] = 0, 0.
    np.testing.assert_array_equal(candidate.predict_residual(zero), np.zeros((len(zero), 2)))
    np.testing.assert_array_equal(candidate.predict_positions(zero), zero[["origin_x", "origin_y"]])
    np.testing.assert_array_equal(models["zero_origin_no_ball"].predict_positions(no_ball),
                                  predictions["zero_origin_no_ball"])
    # Fresh high-level inference on actual raw histories; reversed target order must survive.
    reversed_prediction = candidate.predict(history, keys.iloc[::-1].reset_index(drop=True))
    np.testing.assert_allclose(reversed_prediction[["x", "y"]].to_numpy()[::-1], predictions[CANDIDATE],
                               rtol=0, atol=1e-12)
    try:
        candidate.predict(history, keys.assign(x=0., y=0.))
    except ValueError:
        pass
    else:
        raise AssertionError("High-level inference accepted labels")
    del history, injected

    prediction_only = keys.copy()
    for name, prediction in predictions.items():
        prediction_only[name+"_x"], prediction_only[name+"_y"] = prediction[:, 0], prediction[:, 1]
    prediction_only.to_csv(directory / "predictions_before_labels.csv", index=False)
    predicted_at = now()
    # Explicit label boundary: no future x/y appeared in any inference row above.
    labels = _read_subset(data, "output", ids, FUTURE_KEYS+["x", "y"])
    if labels.duplicated(FUTURE_KEYS).any() or not labels[FUTURE_KEYS].equals(keys):
        raise AssertionError("Label association changed keys or order")
    truth = labels[["x", "y"]].to_numpy(dtype=float)
    all_scores = {name: score(truth, prediction) for name, prediction in predictions.items()}
    short = rows.frame_id.to_numpy() <= 5
    short_scores = {name: score(truth[short], prediction[short]) for name, prediction in predictions.items()}
    diagnostics = keys.copy()
    diagnostics["player_role"] = rows.player_role
    diagnostics["play_direction"] = rows.play_direction
    diagnostics["horizon_bin"] = pd.cut(rows.frame_id, [0,5,10,20,np.inf],
                                        labels=["01-05","06-10","11-20","21+"]).astype(str)
    for suffix, columns in [("horizon",["horizon_bin"]), ("frame",["frame_id"]),
                             ("game",["game_id"]), ("role",["player_role"]),
                             ("direction",["play_direction"])]:
        _group_table(diagnostics, truth, predictions, columns).to_csv(directory / ("by_"+suffix+".csv"), index=False)
    game_short = _group_table(diagnostics.loc[short].reset_index(drop=True), truth[short],
                               {n:p[short] for n,p in predictions.items()}, ["game_id"])
    game_short.to_csv(directory / "by_game_first5.csv", index=False)
    scored = prediction_only.copy()
    scored["true_x"], scored["true_y"] = truth[:,0], truth[:,1]
    scored.to_csv(directory / "scored_predictions.csv", index=False)
    summaries = []
    for name in METHODS:
        summaries.append({"method":name,"candidate":name==CANDIDATE,
                          "RMSE":all_scores[name]["coordinate_rmse_yards"],
                          "first5_RMSE":short_scores[name]["coordinate_rmse_yards"],
                          "rows":len(rows)})
    pd.DataFrame(summaries).to_csv(directory / "summary.csv",index=False)
    game_table = pd.read_csv(directory / "by_game.csv")
    pairs = {}
    for reference in ["constant_velocity","zero_origin_full","route_a"]:
        delta = game_table[CANDIDATE+"_rmse"]-game_table[reference+"_rmse"]
        pairs[reference] = {"games":len(delta),"candidate_better_games":int((delta<0).sum()),
                            "median_rmse_change":float(delta.median())}
    initial = candidate.initial_residual_velocity(context)
    boundary = {}
    for name, prediction in predictions.items():
        outside = (prediction[:,0]<0)|(prediction[:,0]>120)|(prediction[:,1]<0)|(prediction[:,1]>160/3)
        boundary[name] = {"outside_field_rows":int(outside.sum()),"clipped_rows":0}
    result = {
        "split":label,"freeze_sha256":freeze_hash,"candidate_locked_before_evaluation":CANDIDATE,
        "games":len(ids),"plays":expected["plays"],"target_sequences":len(context),"target_rows":len(rows),
        "target_key_sha256":frame_digest(keys,FUTURE_KEYS),"scores":all_scores,"first5_scores":short_scores,
        "candidate_game_comparisons":pairs,"boundaries":boundary,
        "max_future_frame":int(rows.frame_id.max()),
        "initial_speed_correction_mean_squared":float(np.mean(np.sum(initial**2,axis=1))),
        "prediction_file_sha256":digest(directory / "predictions_before_labels.csv"),
        "scored_prediction_file_sha256":digest(directory / "scored_predictions.csv"),
        "checks":{"no_fit_called":True,"same_keys_for_all_models":True,"full_horizons":True,
                  "labels_loaded_after_prediction":True,"independent_RMSE_formula":True,
                  "zero_origin":True,"label_injection_invariance":True,"no_ball_without_ball_columns":True,
                  "reverse_order_high_level_interface":True,"source_and_model_hashes_verified":True,
                  "no_post_holdout_selection":True,"all_predictions_finite":True},
    }
    if label == "dev_validation":
        expected_scores = manifest["development_validation_expected_scores"]
        for name in METHODS:
            if not np.isclose(all_scores[name]["coordinate_rmse_yards"],expected_scores[name],rtol=0,atol=1e-10):
                raise AssertionError(f"Fresh development score differs from historical evidence: {name}")
    # On repeats, recompute predictions then compare against the first fixed result, rather than returning it.
    if existing:
        reference_result = json.loads((directory / "first_metrics.json").read_text(encoding="utf-8"))
        if reference_result["target_key_sha256"] != result["target_key_sha256"]:
            raise AssertionError("Target rows changed on reproduction")
        for name in METHODS:
            for metric in ["coordinate_rmse_yards","x_rmse_yards","y_rmse_yards"]:
                if not np.isclose(reference_result["scores"][name][metric],all_scores[name][metric],rtol=0,atol=1e-10):
                    raise AssertionError("Frozen-model reproduction score changed")
        np.testing.assert_allclose(pd.read_csv(directory / "first_predictions.csv")[[CANDIDATE+"_x",CANDIDATE+"_y"]],
                                   predictions[CANDIDATE],rtol=0,atol=1e-10)
    else:
        prediction_only.to_csv(directory / "first_predictions.csv",index=False)
        dump(directory / "first_metrics.json",result)
        dump(first_path,{"first_scored_at_utc":now(),"predictions_completed_at_utc":predicted_at,
                         "freeze_sha256":freeze_hash,"target_key_sha256":result["target_key_sha256"],
                         "candidate":CANDIDATE,"model_switching_after_score":False})
    result["execution"] = {"mode":"reproduction" if existing else "first_frozen_evaluation",
                           "recomputed_predictions":True,"completed_at_utc":now()}
    dump(directory / "metrics.json",result)
    return result


def predict_public_examples(manifest: dict | None = None) -> dict:
    manifest = verify_freeze(False) if manifest is None else manifest
    data = (ROOT / manifest["data_dir_relative"]).resolve()
    history = pd.read_csv(data / "test_input.csv")
    keys = pd.read_csv(data / "test.csv",dtype={"id":str})
    template = pd.read_csv(data / "sample_submission.csv",dtype={"id":str})
    model = frozen_models(manifest)[CANDIDATE]
    predictions = model.predict(history,keys)
    if len(predictions)!=5837 or not predictions.id.equals(keys.id) or not keys.id.equals(template.id):
        raise AssertionError("Example target IDs/order changed")
    output = predictions[["id","x","y"]]
    output.to_csv(FINAL / "example_predictions.csv",index=False)
    return {"rows":len(output),"ids_match":True,"finite":bool(np.isfinite(output[["x","y"]]).all().all()),
            "scored":False,"future_truth_used":False,"output":"final_v1/example_predictions.csv"}
