import unittest

import numpy as np
import pandas as pd

from ml.features import FEATURES, TARGET

from ml.evaluation import evaluate_cross_validation

from ml.train_boosting import (
    build_boosting_model,
    build_candidate_models
)

from ml.tune_models import (
    build_search_spaces,
    tune_model
)


class TestBoosting(unittest.TestCase):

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

    def test_boosting_prediction(self):

        pipeline = build_boosting_model()

        pipeline.fit(self.X, self.y)

        predictions = pipeline.predict(self.X)

        self.assertEqual(
            len(predictions),
            len(self.y)
        )

        self.assertTrue(
            np.isfinite(predictions).all()
        )

    def test_number_of_estimators(self):

        pipeline = build_boosting_model()

        pipeline.fit(self.X, self.y)

        model = pipeline.named_steps["model"]

        self.assertEqual(
            model.n_estimators_,
            100
        )

    def test_learning_rate(self):

        pipeline = build_boosting_model()

        model = pipeline.named_steps["model"]

        self.assertEqual(
            model.learning_rate,
            0.1
        )

    def test_candidate_models(self):

        models = build_candidate_models()

        self.assertEqual(len(models), 5)

        self.assertIn(
            "GradientBoosting",
            models
        )

    def test_search_spaces(self):

        spaces = build_search_spaces()

        self.assertEqual(len(spaces), 3)

        self.assertIn(
            "GradientBoosting",
            spaces
        )

    def test_valid_search_parameters(self):

        models = build_candidate_models()

        spaces = build_search_spaces()

        for name, space in spaces.items():

            valid_params = models[name].get_params()

            for parameter in space:

                self.assertIn(
                    parameter,
                    valid_params
                )

    def test_cross_validation(self):

        pipeline = build_boosting_model()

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

    def test_randomized_search(self):

        pipeline = build_boosting_model()

        search_space = {

            "model__n_estimators": [10, 20],

            "model__max_depth": [2, 3]
        }

        estimator, params, metrics = tune_model(

            name="TestGradientBoosting",

            pipeline=pipeline,

            search_space=search_space,

            X_train=self.X,

            y_train=self.y,

            n_iter=2
        )

        self.assertIn(
            "model__n_estimators",
            params
        )

        self.assertGreaterEqual(
            metrics["mae"],
            0
        )

        predictions = estimator.predict(self.X)

        self.assertTrue(
            np.isfinite(predictions).all()
        )

    def test_reproducibility(self):

        first = build_boosting_model()

        second = build_boosting_model()

        first.fit(self.X, self.y)

        second.fit(self.X, self.y)

        np.testing.assert_allclose(

            first.predict(self.X),

            second.predict(self.X)
        )


if __name__ == "__main__":

    unittest.main()