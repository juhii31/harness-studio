import unittest

import pandas as pd
import numpy as np

from ml.features import (
    FEATURES,
    LEAKAGE_COLUMNS,
    TARGET
)

from ml.prepare_dataset import (
    clean_dataset,
    select_features
)


class TestFeatures(unittest.TestCase):

    def setUp(self):

        self.df = pd.DataFrame([{
            "workload_id": "task-1",
            "data_source": "simulated",
            "prompt_length": 100,
            "prompt_word_count": 20,
            "document_count": 5,
            "document_size_kb": 250.0,
            "available_tools": 3,
            "task_type": "summarization",
            "model_name": "simulated_small",
            "actual_tool_calls": 2,
            "execution_time_ms": 50.0
        }])

    def test_valid_record(self):

        result = clean_dataset(self.df)

        self.assertEqual(len(result), 1)

    def test_feature_count(self):

        result = select_features(self.df)

        self.assertEqual(
            len(result.columns),
            8
        )

    def test_no_data_leakage(self):

        result = select_features(self.df)

        for column in LEAKAGE_COLUMNS:

            self.assertNotIn(
                column,
                result.columns
            )

    def test_target_retained(self):

        result = select_features(self.df)

        self.assertIn(TARGET, result.columns)

    def test_duplicate_removal(self):

        duplicated = pd.concat(
            [self.df, self.df],
            ignore_index=True
        )

        result = clean_dataset(duplicated)

        self.assertEqual(len(result), 1)

    def test_missing_value(self):

        self.df.loc[0, "prompt_length"] = np.nan

        with self.assertRaises(ValueError):

            clean_dataset(self.df)

    def test_negative_execution_time(self):

        self.df.loc[0, TARGET] = -10

        with self.assertRaises(ValueError):

            clean_dataset(self.df)

    def test_invalid_task_type(self):

        self.df.loc[0, "task_type"] = "unknown"

        with self.assertRaises(ValueError):

            clean_dataset(self.df)

    def test_infinite_value(self):

        self.df.loc[0, TARGET] = np.inf

        with self.assertRaises(ValueError):

            clean_dataset(self.df)

    def test_feature_order(self):

        result = select_features(self.df)

        self.assertEqual(
            result.columns.tolist(),
            FEATURES + [TARGET]
        )


if __name__ == "__main__":

    unittest.main()