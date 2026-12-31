import unittest
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd

from ml.final_evaluation import (

    load_model_config,

    reconstruct_model,

    build_prediction_report,

    analyze_residuals,

    evaluate_groups,

    calculate_permutation_importance
)

from ml.features import FEATURES


class TestFinalEvaluation(unittest.TestCase):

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
                ][(i // 3) % 3]
            })

        self.X = pd.DataFrame(records)

        self.y = pd.Series(

            [20.0 + i * 2 for i in range(60)]
        )

        self.predictions = (
            self.y.to_numpy() - 5
        )

        self.report = build_prediction_report(

            self.X,

            self.y,

            self.predictions
        )

    def test_missing_config(self):

        with tempfile.TemporaryDirectory() as tmp:

            path = Path(tmp) / "missing.json"

            with self.assertRaises(FileNotFoundError):

                load_model_config(path)

    def test_model_reconstruction(self):

        config = {

            "model_name": "LinearRegression",

            "configuration": "original",

            "best_params": {}
        }

        pipeline = reconstruct_model(config)

        pipeline.fit(self.X, self.y)

        predictions = pipeline.predict(self.X)

        self.assertTrue(
            np.isfinite(predictions).all()
        )

    def test_invalid_model(self):

        config = {

            "model_name": "UnknownModel",

            "best_params": {}
        }

        with self.assertRaises(ValueError):

            reconstruct_model(config)

    def test_prediction_report(self):

        self.assertEqual(

            len(self.report),

            len(self.y)
        )

        self.assertIn(

            "residual_ms",

            self.report.columns
        )

    def test_residual_calculation(self):

        np.testing.assert_allclose(

            self.report["residual_ms"],

            5.0
        )

    def test_absolute_error(self):

        np.testing.assert_allclose(

            self.report["absolute_error_ms"],

            5.0
        )

    def test_underprediction_count(self):

        metrics = analyze_residuals(
            self.report
        )

        self.assertEqual(

            metrics["underprediction_count"],

            60
        )

    def test_p95_error(self):

        metrics = analyze_residuals(
            self.report
        )

        self.assertAlmostEqual(

            metrics["p95_absolute_error_ms"],

            5.0
        )

    def test_group_evaluation(self):

        results = evaluate_groups(

            self.report,

            "task_type"
        )

        self.assertEqual(len(results), 3)

        self.assertEqual(

            results["records"].sum(),

            60
        )

    def test_permutation_importance(self):

        pipeline = reconstruct_model({

            "model_name": "LinearRegression",

            "best_params": {}
        })

        importance = calculate_permutation_importance(

            pipeline,

            self.X,

            self.y
        )

        self.assertEqual(

            len(importance),

            len(FEATURES)
        )

        self.assertTrue(

            np.isfinite(
                importance["importance_mean_ms"]
            ).all()
        )


if __name__ == "__main__":

    unittest.main()