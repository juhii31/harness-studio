import unittest

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

from ml.dataset import split_dataset

from ml.preprocessing import (
    build_preprocessor,
    build_model_pipeline
)

from ml.features import FEATURES, TARGET


class TestPreprocessing(unittest.TestCase):

    def setUp(self):

        records = []

        task_types = [
            "calculation",
            "summarization",
            "analysis"
        ]

        model_names = [
            "simulated_small",
            "simulated_medium",
            "simulated_large"
        ]

        for i in range(100):

            records.append({
                "prompt_length": 50 + i,
                "prompt_word_count": 10 + i,
                "document_count": i,
                "document_size_kb": i * 10.0,
                "available_tools": (i % 3) + 1,
                "task_type": task_types[i % 3],
                "model_name": model_names[(i // 3) % 3],
                TARGET: 20.0 + i * 2
            })

        self.df = pd.DataFrame(records)

    def test_split_size(self):

        X_train, X_test, y_train, y_test = (
            split_dataset(self.df)
        )

        self.assertEqual(len(X_train), 80)
        self.assertEqual(len(X_test), 20)

        self.assertEqual(len(y_train), 80)
        self.assertEqual(len(y_test), 20)

    def test_feature_count(self):

        X_train, _, _, _ = split_dataset(
            self.df
        )

        self.assertEqual(
            X_train.shape[1],
            7
        )

    def test_target_not_in_features(self):

        X_train, _, _, _ = split_dataset(
            self.df
        )

        self.assertNotIn(
            TARGET,
            X_train.columns
        )

    def test_no_split_overlap(self):

        X_train, X_test, _, _ = (
            split_dataset(self.df)
        )

        overlap = set(X_train.index).intersection(
            X_test.index
        )

        self.assertEqual(len(overlap), 0)

    def test_reproducible_split(self):

        first = split_dataset(self.df)

        second = split_dataset(self.df)

        pd.testing.assert_frame_equal(
            first[0],
            second[0]
        )

    def test_transformed_feature_count(self):

        preprocessor = build_preprocessor()

        transformed = preprocessor.fit_transform(
            self.df[FEATURES]
        )

        self.assertEqual(
            transformed.shape[1],
            11
        )

    def test_scaled_mean(self):

        preprocessor = build_preprocessor()

        transformed = preprocessor.fit_transform(
            self.df[FEATURES]
        )

        numerical = transformed[:, :5]

        np.testing.assert_allclose(
            numerical.mean(axis=0),
            np.zeros(5),
            atol=1e-8
        )

    def test_unknown_category(self):

        preprocessor = build_preprocessor()

        preprocessor.fit(self.df[FEATURES])

        new_record = self.df[FEATURES].iloc[
            [0]
        ].copy()

        new_record["task_type"] = "unknown"

        transformed = preprocessor.transform(
            new_record
        )

        self.assertEqual(
            transformed.shape,
            (1, 11)
        )

    def test_no_scaling(self):

        preprocessor = build_preprocessor(
            scale_numeric=False
        )

        transformed = preprocessor.fit_transform(
            self.df[FEATURES]
        )

        self.assertEqual(
            transformed[0, 0],
            self.df.iloc[0]["prompt_length"]
        )

    def test_model_pipeline(self):

        X_train, X_test, y_train, _ = (
            split_dataset(self.df)
        )

        pipeline = build_model_pipeline(
            LinearRegression()
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        self.assertEqual(
            len(predictions),
            len(X_test)
        )

        self.assertTrue(
            np.isfinite(predictions).all()
        )


if __name__ == "__main__":

    unittest.main()