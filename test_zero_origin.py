"""Small synthetic checks for the new constraint and ablation; no project model training."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from residual_model import FUTURE_KEYS
from zero_origin_model import ZeroOriginRidge, features, inference_rows, make_context


def example(horizon: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    history = pd.DataFrame([
        dict(game_id=1, play_id=2, nfl_id=3, frame_id=h, player_to_predict=True,
             x=119.5 + h * .1, y=53.2, s=2.0, dir=90.0, num_frames_output=horizon,
             player_role="Targeted Receiver", play_direction="left", ball_land_x=125., ball_land_y=57.)
        for h in range(1, 4)
    ])
    targets = pd.DataFrame([
        dict(game_id=1, play_id=2, nfl_id=3, frame_id=h, id=f"target-{h}")
        for h in range(1, horizon + 1)
    ])
    return history, targets


class ZeroOriginChecks(unittest.TestCase):
    def fitted(self, include_ball: bool = True, horizon: int = 5):
        history, target = example(horizon)
        rows = inference_rows(make_context(history, include_ball), target, include_ball)
        # Positive x and negative y residuals per second; this is a sign/constraint test, not tuning.
        y = rows.horizon_seconds.to_numpy()[:, None] * np.asarray([[.5, -.25]])
        model = ZeroOriginRidge(include_ball, alpha=100.).fit(rows, y)
        return history, target, rows, model

    def test_origin_sign_and_units(self):
        _, _, rows, model = self.fitted()
        np.testing.assert_allclose(model.predict_residual(rows), rows.horizon_seconds.to_numpy()[:, None] * [[.5, -.25]], atol=1e-10)
        self.assertEqual(rows.horizon_seconds.iloc[0], .1)
        at_origin = rows.copy()
        at_origin["frame_id"] = 0
        at_origin["horizon_seconds"] = 0.
        np.testing.assert_array_equal(model.predict_residual(at_origin), np.zeros((len(rows), 2)))
        np.testing.assert_array_equal(model.predict_positions(at_origin), at_origin[["origin_x", "origin_y"]].to_numpy())

    def test_ball_free_end_to_end_and_order(self):
        history, target, rows, model = self.fitted(include_ball=False)
        stripped = history.drop(columns=["ball_land_x", "ball_land_y"])
        reversed_targets = target.iloc[::-1].reset_index(drop=True)
        output = model.predict(stripped, reversed_targets)
        self.assertEqual(output.id.tolist(), reversed_targets.id.tolist())
        changed = history.copy()
        changed["ball_land_x"] = np.nan
        changed["ball_land_y"] = -9999.
        np.testing.assert_array_equal(output[["x", "y"]], model.predict(changed, reversed_targets)[["x", "y"]])
        self.assertEqual(features(rows, False).shape[1], 9)
        with self.assertRaises((ValueError, AttributeError)):
            ZeroOriginRidge(True).predict(stripped, target)

    def test_label_isolation(self):
        history, target, rows, model = self.fitted()
        modified = rows.copy()
        for name in ["true_x", "true_y", "residual_x", "residual_y"]:
            modified[name] = np.nan
        np.testing.assert_array_equal(model.predict_positions(rows), model.predict_positions(modified))
        with self.assertRaises(ValueError):
            model.predict(history, target.assign(x=1., y=2.))

    def test_long_horizon_zero_speed_no_clipping_and_reload(self):
        history, target, rows, model = self.fitted(horizon=94)
        self.assertEqual(len(model.predict(history, target)), 94)
        self.assertTrue(np.isfinite(model.predict_positions(rows)).all())
        self.assertGreater(model.predict_positions(rows)[:, 0].max(), 120.)
        zero = history.copy()
        zero["s"] = 0.
        zero["dir"] = 360.
        output_zero = model.predict(zero, target)
        self.assertTrue(np.isfinite(output_zero[["x", "y"]]).all().all())
        zero0 = zero.copy()
        zero0["dir"] = 0.
        np.testing.assert_allclose(output_zero[["x", "y"]], model.predict(zero0, target)[["x", "y"]], atol=1e-12)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.npz"
            model.save(path)
            np.testing.assert_array_equal(model.predict_positions(rows), ZeroOriginRidge.load(path).predict_positions(rows))

    def test_reject_bad_keys_and_frames(self):
        history, target = example()
        with self.assertRaises(ValueError):
            make_context(pd.concat([history, history.iloc[[0]]]))
        with self.assertRaises(ValueError):
            make_context(history.drop(index=1))
        context = make_context(history)
        with self.assertRaises(ValueError):
            inference_rows(context, pd.concat([target, target.iloc[[0]]]))
        with self.assertRaises(ValueError):
            inference_rows(context, target.iloc[:-1])
        with self.assertRaises(ValueError):
            inference_rows(context, target.assign(nfl_id=999))
        with self.assertRaises(ValueError):
            inference_rows(context, target.assign(frame_id=0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
