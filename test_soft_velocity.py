"""Math/interface tests with fixed coefficients: no model fit or solve calls."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from soft_velocity_model import SoftVelocityRidge
from test_zero_origin import example
from zero_origin_model import features, inference_rows, make_context


class SoftVelocityChecks(unittest.TestCase):
    def fixture(self, horizon=5):
        history, keys = example(horizon)
        context = make_context(history)
        rows = inference_rows(context, keys)
        model = SoftVelocityRidge(np.arange(14) / 10., np.arange(1, 15, dtype=float))
        model.coef = np.arange(30, dtype=float).reshape(15, 2) / 100.
        return model, context, rows, history, keys

    def test_origin_matrix_and_derivative(self):
        model, context, rows, _, _ = self.fixture()
        C = model.origin_design(context)
        zero = context.copy()
        zero["horizon_seconds"], zero["frame_id"] = 0., 0
        expected = np.column_stack([np.ones(len(zero)), (features(zero, True) - model.mean) / model.scale])
        np.testing.assert_array_equal(C, expected)
        # With nonzero saved means, standardized time at raw zero must NOT be zero.
        self.assertNotEqual(float(C[0, 6]), 0.)
        near = rows.head(1).copy()
        near["horizon_seconds"], near["frame_id"] = 1e-8, 1e-7
        np.testing.assert_allclose(model.predict_residual(near) / 1e-8,
                                   model.initial_residual_velocity(context), atol=1e-6, rtol=0)
        zero = rows.copy()
        zero["horizon_seconds"], zero["frame_id"] = 0., 0
        np.testing.assert_array_equal(model.predict_residual(zero), np.zeros((len(zero), 2)))
        with self.assertRaises(ValueError):
            model.origin_design(context.iloc[[0, 0]])

    def test_normalization_psd_zero_strength_and_objective_gradient(self):
        model, context, rows, _, _ = self.fixture()
        D, C = model._design(rows), model.origin_design(context)
        Y = np.column_stack([np.linspace(.1, .5, len(rows)), np.linspace(-.2, -.6, len(rows))])
        terms = model.normal_terms(D, Y, C)
        expected = .1 * len(D) / len(C) * (C.T @ C)
        np.testing.assert_allclose(terms["velocity_penalty"], expected, rtol=0, atol=1e-12)
        self.assertEqual(terms["ridge_penalty"][0, 0], 0.)
        self.assertGreater(terms["velocity_penalty"][0, 0], 0.)
        self.assertGreaterEqual(np.linalg.eigvalsh(terms["velocity_penalty"]).min(), -1e-10)
        unpenalized = SoftVelocityRidge(model.mean, model.scale, strength=0.)
        zero_terms = unpenalized.normal_terms(D, Y, C)
        np.testing.assert_array_equal(zero_terms["system"], D.T @ D + terms["ridge_penalty"])
        # Repeating the complete endpoint distribution must not change the normalized penalty.
        repeated = model.normal_terms(D, Y, np.repeat(C, 3, axis=0))
        np.testing.assert_allclose(repeated["velocity_penalty"], terms["velocity_penalty"], rtol=0, atol=1e-12)
        beta = model.coef.copy()
        analytic = 2 / len(D) * (terms["system"] @ beta - terms["rhs"])
        for j, axis in [(0, 0), (6, 1), (12, 0)]:
            epsilon = 1e-6
            plus, minus = beta.copy(), beta.copy()
            plus[j, axis] += epsilon
            minus[j, axis] -= epsilon
            numeric = (model.objective_terms(D, Y, C, plus)["total_objective"]
                       - model.objective_terms(D, Y, C, minus)["total_objective"]) / (2 * epsilon)
            self.assertAlmostEqual(float(analytic[j, axis]), numeric, places=7)

    def test_labels_order_long_horizon_and_serialization(self):
        model, _, rows, history, keys = self.fixture(94)
        changed = rows.copy()
        for label in ["true_x", "true_y", "residual_x", "residual_y"]:
            changed[label] = np.nan
        np.testing.assert_array_equal(model.predict_positions(rows), model.predict_positions(changed))
        reverse = keys.iloc[::-1].reset_index(drop=True)
        output = model.predict(history, reverse)
        self.assertEqual(output.id.tolist(), reverse.id.tolist())
        self.assertEqual(len(output), 94)
        self.assertTrue(np.isfinite(output[["x", "y"]]).all().all())
        with self.assertRaises(ValueError):
            model.predict(history, keys.assign(x=0., y=0.))
        with self.assertRaises(RuntimeError):
            model.fit(rows, np.zeros((len(rows), 2)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            model.save(path)
            loaded = SoftVelocityRidge.load(path)
            np.testing.assert_array_equal(model.predict_positions(rows), loaded.predict_positions(rows))
            np.testing.assert_array_equal(model.initial_residual_velocity(make_context(history)),
                                           loaded.initial_residual_velocity(make_context(history)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
