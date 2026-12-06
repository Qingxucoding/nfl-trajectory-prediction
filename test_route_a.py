"""Deterministic interface/design checks; no fit calls and no project training."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from route_a_model import BALL_MASK, NONBALL_MASK, RouteARidge
from test_zero_origin import example
from zero_origin_model import ZeroOriginRidge, features, inference_rows, make_context


class RouteAChecks(unittest.TestCase):
    def fixture(self, horizon=5):
        history, targets = example(horizon)
        rows = inference_rows(make_context(history), targets)
        # Deliberately nonzero centers to catch applying time before standardization.
        model = RouteARidge(np.arange(14, dtype=float) / 10., np.arange(1, 15, dtype=float))
        model.coef = np.arange(30, dtype=float).reshape(15, 2) / 100.
        return model, history, targets, rows

    def test_exact_grouped_design(self):
        model, _, _, rows = self.fixture()
        z = (features(rows, True) - model.mean) / model.scale
        t = rows.horizon_seconds.to_numpy()
        design = model._design(rows)
        np.testing.assert_array_equal(design[:, 0], t)
        np.testing.assert_array_equal(design[:, 1:][:, NONBALL_MASK], z[:, NONBALL_MASK] * t[:, None])
        np.testing.assert_array_equal(design[:, 1:][:, BALL_MASK], z[:, BALL_MASK] * (t*t)[:, None])
        at_one = rows.copy()
        at_one["frame_id"], at_one["horizon_seconds"] = 10, 1.
        old = ZeroOriginRidge(True)
        old.mean, old.scale = model.mean, model.scale
        np.testing.assert_array_equal(model._design(at_one), old._design(at_one))

    def test_origin_derivatives_and_addition(self):
        model, _, _, rows = self.fixture()
        zero = rows.copy()
        zero["frame_id"], zero["horizon_seconds"] = 0, 0.
        np.testing.assert_array_equal(model.predict_residual(zero), np.zeros((len(rows), 2)))
        np.testing.assert_array_equal(model.predict_positions(zero), rows[["origin_x", "origin_y"]])
        eps = rows.copy()
        eps["frame_id"], eps["horizon_seconds"] = 1e-6, 1e-7
        components = model.predict_components(eps)
        np.testing.assert_allclose(components["ball"] / 1e-7, 0., atol=1e-6, rtol=0)
        np.testing.assert_allclose(model.predict_residual(eps) / 1e-7,
                                   model.initial_residual_velocity(rows), atol=1e-6, rtol=0)
        self.assertGreater(np.max(np.abs(model.initial_residual_velocity(rows))), 0.)
        predicted = model.predict_positions(rows)
        np.testing.assert_allclose(predicted,
                                   rows[["constant_velocity_x", "constant_velocity_y"]] + model.predict_residual(rows),
                                   atol=1e-12, rtol=0)

    def test_label_free_order_reload_and_boundaries(self):
        model, history, targets, rows = self.fixture(94)
        reversed_targets = targets.iloc[::-1].reset_index(drop=True)
        output = model.predict(history, reversed_targets)
        self.assertEqual(output.id.tolist(), reversed_targets.id.tolist())
        self.assertEqual(len(output), 94)
        self.assertTrue(np.isfinite(output[["x", "y"]]).all().all())
        self.assertGreater(output.x.max(), 120.)
        injected = rows.copy()
        for name in ["true_x", "true_y", "residual_x", "residual_y"]:
            injected[name] = np.nan
        np.testing.assert_array_equal(model.predict_positions(rows), model.predict_positions(injected))
        with self.assertRaises(ValueError):
            model.predict(history, targets.assign(x=0., y=0.))
        wrong_time = rows.copy()
        wrong_time["horizon_seconds"] = wrong_time.horizon_seconds + 1
        with self.assertRaises(ValueError):
            model.predict_positions(wrong_time)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            model.save(path)
            loaded = RouteARidge.load(path)
            np.testing.assert_array_equal(loaded.predict_positions(rows), model.predict_positions(rows))
            np.testing.assert_array_equal(loaded.mean, model.mean)
            np.testing.assert_array_equal(loaded.scale, model.scale)


if __name__ == "__main__":
    unittest.main(verbosity=2)
