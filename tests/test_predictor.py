import unittest
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from sklearn.linear_model import LinearRegression

from ml.features import FEATURES

from ml.preprocessing import build_model_pipeline

from ml.model_store import (
    save_artifact,
    load_artifact
)

from ml.predictor import LatencyPredictor


class TestPredictor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.temp = tempfile.TemporaryDirectory()

        cls.model_path = (
            Path(cls.temp.name) / "test_model.joblib"
        )

        records = []

        for i in range(30):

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
                ][i % 3]
            })

        cls.X = pd.DataFrame(records)

        cls.y = np.array([
            20.0 + i * 2
            for i in range(30)
        ])

        cls.pipeline = build_model_pipeline(
            LinearRegression()
        )

        cls.pipeline.fit(cls.X, cls.y)

        artifact = {

            "pipeline": cls.pipeline,

            "metadata": {

                "artifact_version": 1,

                "model_name": "LinearRegression",

                "model_version": "test-version",

                "features": FEATURES,

                "data_source": "simulated",

                "sklearn_version": sklearn.__version__
            }
        }

        save_artifact(
            artifact,
            cls.model_path
        )

        cls.predictor = LatencyPredictor(
            cls.model_path
        )

    @classmethod
    def tearDownClass(cls):

        cls.temp.cleanup()

    def setUp(self):

        self.features = {

            "prompt_length": 60,

            "prompt_word_count": 12,

            "document_count": 10,

            "document_size_kb": 100.0,

            "available_tools": 2,

            "task_type": "analysis",

            "model_name": "simulated_medium"
        }

    def test_model_exists(self):

        self.assertTrue(
            self.model_path.exists()
        )

    def test_load_artifact(self):

        artifact = load_artifact(
            self.model_path
        )

        self.assertIn("pipeline", artifact)

        self.assertIn("metadata", artifact)

    def test_missing_model(self):

        with self.assertRaises(FileNotFoundError):

            load_artifact(
                Path(self.temp.name) / "missing.joblib"
            )

    def test_valid_prediction(self):

        result = self.predictor.predict(
            self.features
        )

        self.assertGreaterEqual(
            result.predicted_execution_time_ms,
            0
        )

    def test_prediction_metadata(self):

        result = self.predictor.predict(
            self.features
        )

        self.assertEqual(
            result.model_version,
            "test-version"
        )

    def test_missing_feature(self):

        del self.features["document_count"]

        with self.assertRaises(ValueError):

            self.predictor.predict(self.features)

    def test_negative_document_count(self):

        self.features["document_count"] = -5

        with self.assertRaises(ValueError):

            self.predictor.predict(self.features)

    def test_invalid_task_type(self):

        self.features["task_type"] = "unknown"

        with self.assertRaises(ValueError):

            self.predictor.predict(self.features)

    def test_invalid_model_name(self):

        self.features["model_name"] = "unknown"

        with self.assertRaises(ValueError):

            self.predictor.predict(self.features)

    def test_nan_feature(self):

        self.features["document_size_kb"] = float("nan")

        with self.assertRaises(ValueError):

            self.predictor.predict(self.features)

    def test_fractional_document_count(self):

        self.features["document_count"] = 2.5

        with self.assertRaises(ValueError):

            self.predictor.predict(self.features)

    def test_serialization_consistency(self):

        loaded = load_artifact(
            self.model_path
        )["pipeline"]

        np.testing.assert_allclose(

            self.pipeline.predict(self.X),

            loaded.predict(self.X)
        )

    def test_repeated_predictions(self):

        first = self.predictor.predict(
            self.features
        )

        second = self.predictor.predict(
            self.features
        )

        self.assertEqual(

            first.predicted_execution_time_ms,

            second.predicted_execution_time_ms
        )

    def test_unexpected_feature(self):

        self.features["actual_retries"] = 2

        with self.assertRaises(ValueError):

            self.predictor.predict(self.features)


if __name__ == "__main__":

    unittest.main()