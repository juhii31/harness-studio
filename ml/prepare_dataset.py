from pathlib import Path

import pandas as pd
import numpy as np

from ml.features import (
    FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    VALID_TASK_TYPES,
    VALID_MODEL_NAMES,
    TARGET
)


INPUT_PATH = Path("data/execution_dataset.csv")

OUTPUT_PATH = Path("data/cleaned_dataset.csv")


def validate_columns(df):

    required_columns = FEATURES + [
        TARGET,
        "workload_id",
        "data_source"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )


def clean_dataset(df):

    validate_columns(df)

    df = df.copy()

    original_count = len(df)

    print("Original records:", original_count)

    # Keep only simulated workloads
    df = df[
        df["data_source"] == "simulated"
    ].copy()

    # Remove exact duplicates
    df = df.drop_duplicates()

    print("After duplicate removal:", len(df))

    # Detect conflicting workload IDs
    if df["workload_id"].duplicated().any():

        raise ValueError(
            "Conflicting duplicate workload IDs"
        )

    # Convert numerical columns
    for column in NUMERICAL_FEATURES + [TARGET]:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Convert infinite values to NaN
    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Normalize categorical values
    for column in CATEGORICAL_FEATURES:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    # Remove incomplete records
    df = df.dropna(
        subset=FEATURES + [
            TARGET,
            "workload_id"
        ]
    )

    print("After missing value removal:", len(df))

    # Validate numerical values
    valid_numeric = (
        (df["prompt_length"] > 0)
        & (df["prompt_word_count"] > 0)
        & (
            df["prompt_word_count"]
            <= df["prompt_length"]
        )
        & (df["document_count"] >= 0)
        & (df["document_size_kb"] >= 0)
        & (df["available_tools"] >= 1)
        & (df[TARGET] > 0)
    )

    # Validate integer-valued features
    integer_features = [
        "prompt_length",
        "prompt_word_count",
        "document_count",
        "available_tools"
    ]

    for column in integer_features:

        valid_numeric &= (
            df[column] % 1 == 0
        )

    # Validate categorical values
    valid_categories = (
        df["task_type"].isin(VALID_TASK_TYPES)
        & df["model_name"].isin(VALID_MODEL_NAMES)
    )

    df = df[
        valid_numeric & valid_categories
    ].copy()

    if df.empty:

        raise ValueError(
            "No valid records remain after cleaning"
        )

    print("After validation:", len(df))

    print(
        "Total removed records:",
        original_count - len(df)
    )

    return df.reset_index(drop=True)


def select_features(df):

    return df[
        FEATURES + [TARGET]
    ].copy()


def prepare_dataset(
    input_path=INPUT_PATH,
    output_path=OUTPUT_PATH
):

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    cleaned_df = clean_dataset(df)

    final_df = select_features(cleaned_df)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    final_df.to_csv(
        output_path,
        index=False
    )

    print("\nDATASET PREPARATION COMPLETED")

    print("Final records:", len(final_df))

    print("Prediction features:", len(FEATURES))

    print("Total columns:", len(final_df.columns))

    print("Target:", TARGET)

    print("Saved to:", output_path)

    return final_df


if __name__ == "__main__":

    prepare_dataset()