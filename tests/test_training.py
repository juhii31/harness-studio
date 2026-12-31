import unittest

import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from ml.evaluation import (
    calculate_metrics,
    evaluate_cross_validation
)

from ml.preprocessing import build_model_pipeline

from ml.train_baseline import build_models

from ml.features import FEATURES, TARGET


class TestTraining(unittest.TestCase):

    def setUp(self):

        records = []

        for i in range(60):

            records.append({
                "prompt_length": 50 + i,
                "prompt_word_count": 10 + i,
                "document_count": i,
                "document_size_kb": i * 10.0,
                "available_tools": (i % 3) + 1,

                "task_type": [
                    "calculation",
                    "summarization",
                    "analysis"
                ][i % 3],

                "model_name": [
                    "simulated_small",
                    "simulated_medium",
                    "simulated_large"
                ][(i // 3) % 3],

                TARGET: 20.0 + i * 2
            })

        df = pd.DataFrame(records)

        self.X = df[FEATURES]

        self.y = df[TARGET]

    def test_perfect_predictions(self):

        metrics = calculate_metrics(
            [10, 20, 30],
            [10, 20, 30]
        )

        self.assertEqual(metrics["mae"], 0)

        self.assertEqual(metrics["rmse"], 0)

        self.assertEqual(metrics["r2"], 1)

    def test_mae_calculation(self):

        metrics = calculate_metrics(
            [10, 20],
            [15, 25]
        )

        self.assertEqual(metrics["mae"], 5)

    def test_rmse_calculation(self):

        metrics = calculate_metrics(
            [10, 20],
            [10, 30]
        )

        self.assertAlmostEqual(
            metrics["rmse"],
            np.sqrt(50)
        )

    def test_dummy_prediction(self):

        pipeline = build_model_pipeline(
            DummyRegressor(strategy="mean")
        )

        pipeline.fit(self.X, self.y)

        predictions = pipeline.predict(self.X)

        np.testing.assert_allclose(
            predictions,
            self.y.mean()
        )

    def test_linear_prediction(self):

        pipeline = build_model_pipeline(
            LinearRegression()
        )

        pipeline.fit(self.X, self.y)

        predictions = pipeline.predict(self.X)

        self.assertEqual(
            len(predictions),
            len(self.y)
        )

        self.assertTrue(
            np.isfinite(predictions).all()
        )

    def test_cross_validation(self):

        pipeline = build_model_pipeline(
            LinearRegression()
        )

        results = evaluate_cross_validation(
            pipeline,
            self.X,
            self.y
        )

        self.assertIn("mae", results)

        self.assertIn("rmse", results)

        self.assertIn("r2", results)

        self.assertGreaterEqual(
            results["mae"],
            0
        )

    def test_model_registry(self):

        models = build_models()

        self.assertIn(
            "DummyRegressor",
            models
        )

        self.assertIn(
            "LinearRegression",
            models
        )

    def test_linear_beats_baseline(self):

        models = build_models()

        baseline = evaluate_cross_validation(
            models["DummyRegressor"],
            self.X,
            self.y
        )

        linear = evaluate_cross_validation(
            models["LinearRegression"],
            self.X,
            self.y
        )

        self.assertLess(
            linear["mae"],
            baseline["mae"]
        )


if __name__ == "__main__":

    unittest.main()