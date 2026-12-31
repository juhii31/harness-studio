import unittest

import numpy as np
import pandas as pd

from ml.features import FEATURES, TARGET

from ml.evaluation import evaluate_cross_validation

from ml.train_trees import (
    build_tree_models,
    build_all_models
)


class TestTreeModels(unittest.TestCase):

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

                TARGET: 20.0 + (i ** 2) * 0.1
            })

        df = pd.DataFrame(records)

        self.X = df[FEATURES]

        self.y = df[TARGET]

        self.models = build_tree_models()

    def test_model_registry(self):

        self.assertIn(
            "DecisionTree",
            self.models
        )

        self.assertIn(
            "RandomForest",
            self.models
        )

    def test_all_models(self):

        models = build_all_models()

        self.assertEqual(len(models), 4)

    def test_decision_tree_prediction(self):

        pipeline = self.models["DecisionTree"]

        pipeline.fit(self.X, self.y)

        predictions = pipeline.predict(self.X)

        self.assertEqual(
            len(predictions),
            len(self.y)
        )

        self.assertTrue(
            np.isfinite(predictions).all()
        )

    def test_random_forest_prediction(self):

        pipeline = self.models["RandomForest"]

        pipeline.fit(self.X, self.y)

        predictions = pipeline.predict(self.X)

        self.assertTrue(
            np.isfinite(predictions).all()
        )

        self.assertTrue(
            (predictions > 0).all()
        )

    def test_tree_depth(self):

        pipeline = self.models["DecisionTree"]

        pipeline.fit(self.X, self.y)

        model = pipeline.named_steps["model"]

        self.assertLessEqual(
            model.get_depth(),
            6
        )

    def test_forest_tree_count(self):

        pipeline = self.models["RandomForest"]

        pipeline.fit(self.X, self.y)

        model = pipeline.named_steps["model"]

        self.assertEqual(
            len(model.estimators_),
            100
        )

    def test_feature_importance(self):

        for pipeline in self.models.values():

            pipeline.fit(self.X, self.y)

            model = pipeline.named_steps["model"]

            importance = model.feature_importances_

            self.assertEqual(
                len(importance),
                11
            )

            self.assertAlmostEqual(
                importance.sum(),
                1.0
            )

    def test_cross_validation(self):

        pipeline = self.models["DecisionTree"]

        metrics = evaluate_cross_validation(
            pipeline,
            self.X,
            self.y
        )

        self.assertTrue(
            np.isfinite(metrics["mae"])
        )

        self.assertGreaterEqual(
            metrics["mae"],
            0
        )

    def test_reproducibility(self):

        first = build_tree_models()["RandomForest"]

        second = build_tree_models()["RandomForest"]

        first.fit(self.X, self.y)

        second.fit(self.X, self.y)

        np.testing.assert_allclose(
            first.predict(self.X),
            second.predict(self.X)
        )

    def test_prediction_range(self):

        for pipeline in self.models.values():

            pipeline.fit(self.X, self.y)

            predictions = pipeline.predict(self.X)

            self.assertTrue(
                (predictions >= self.y.min()).all()
            )

            self.assertTrue(
                (predictions <= self.y.max()).all()
            )


if __name__ == "__main__":

    unittest.main()