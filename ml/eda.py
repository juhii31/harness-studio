from pathlib import Path

import pandas as pd
import numpy as np


DATA_PATH = Path("data/execution_dataset.csv")

TARGET = "execution_time_ms"

FEATURES = [
    "prompt_length",
    "prompt_word_count",
    "task_type",
    "document_count",
    "document_size_kb",
    "model_name",
    "available_tools",
    "max_steps",
    "max_retries",
    "base_delay"
]

DIAGNOSTICS = [
    "actual_model_calls",
    "actual_tool_calls",
    "actual_retries",
    "actual_steps"
]

METADATA = [
    "workload_id",
    "trace_id",
    "data_source"
]


def print_section(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def load_dataset():

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:

        raise ValueError("Dataset is empty")

    required_columns = (
        FEATURES
        + DIAGNOSTICS
        + METADATA
        + [TARGET]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    return df


def inspect_dataset(df):

    print_section("1. DATASET OVERVIEW")

    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\nFirst five rows:")

    print(df.head().to_string(index=False))

    print("\nData types:")

    print(df.dtypes)

    print("\nDataset information:")

    df.info()


def check_data_quality(df):

    print_section("2. DATA QUALITY")

    print("\nMissing values:")

    print(df.isnull().sum())

    print("\nDuplicate rows:")

    print(df.duplicated().sum())

    print("\nDuplicate workload IDs:")

    print(df["workload_id"].duplicated().sum())

    print("\nInvalid execution times:")

    print((df[TARGET] <= 0).sum())

    print("\nNon-finite execution times:")

    print((~np.isfinite(df[TARGET])).sum())

    print("\nData sources:")

    print(df["data_source"].value_counts())


def descriptive_statistics(df):

    print_section("3. DESCRIPTIVE STATISTICS")

    print(
        df.describe()
        .round(3)
        .to_string()
    )

    print("\nCategorical statistics:")

    print(
        df[["task_type", "model_name"]]
        .describe()
        .to_string()
    )


def analyze_target(df):

    print_section("4. TARGET VARIABLE ANALYSIS")

    execution_time = df[TARGET]

    print("Mean:", round(execution_time.mean(), 3))

    print("Median:", round(execution_time.median(), 3))

    print("Minimum:", round(execution_time.min(), 3))

    print("Maximum:", round(execution_time.max(), 3))

    print(
        "Standard deviation:",
        round(execution_time.std(), 3)
    )

    print(
        "Skewness:",
        round(execution_time.skew(), 3)
    )

    print("\nLatency percentiles:")

    for percentile in [0.50, 0.90, 0.95, 0.99]:

        value = execution_time.quantile(percentile)

        print(
            f"P{int(percentile * 100)}: "
            f"{value:.3f} ms"
        )


def analyze_task_types(df):

    print_section("5. TASK TYPE ANALYSIS")

    print("\nTask distribution:")

    print(df["task_type"].value_counts())

    summary = df.groupby("task_type")[TARGET].agg([
        "count",
        "mean",
        "median",
        "min",
        "max",
        "std"
    ])

    print("\nLatency by task type:")

    print(summary.round(3).to_string())


def analyze_model_types(df):

    print_section("6. MODEL TYPE ANALYSIS")

    print("\nModel distribution:")

    print(df["model_name"].value_counts())

    summary = df.groupby("model_name")[TARGET].agg([
        "count",
        "mean",
        "median",
        "min",
        "max"
    ])

    print("\nLatency by model type:")

    print(summary.round(3).to_string())


def analyze_combined_features(df):

    print_section("7. MULTIVARIATE ANALYSIS")

    pivot = pd.pivot_table(
        df,
        values=TARGET,
        index="task_type",
        columns="model_name",
        aggfunc="mean"
    )

    print("\nAverage execution time in ms:")

    print(pivot.round(3).to_string())


def analyze_correlations(df):

    print_section("8. FEATURE CORRELATION")

    numeric_features = (
        df[FEATURES]
        .select_dtypes(include="number")
        .columns
        .tolist()
    )

    correlation_matrix = df[
        numeric_features + [TARGET]
    ].corr()

    target_correlation = (
        correlation_matrix[TARGET]
        .drop(TARGET)
        .sort_values(
            key=lambda values: values.abs(),
            ascending=False
        )
    )

    print("\nCorrelation with execution time:")

    print(target_correlation.round(4))

    print("\nFull correlation matrix:")

    print(
        correlation_matrix
        .round(3)
        .to_string()
    )


def detect_outliers(df):

    print_section("9. OUTLIER DETECTION")

    q1 = df[TARGET].quantile(0.25)
    q3 = df[TARGET].quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = df[
        (df[TARGET] < lower_bound)
        | (df[TARGET] > upper_bound)
    ]

    print("Q1:", round(q1, 3))
    print("Q3:", round(q3, 3))
    print("IQR:", round(iqr, 3))

    print(
        "Lower bound:",
        round(lower_bound, 3)
    )

    print(
        "Upper bound:",
        round(upper_bound, 3)
    )

    print("Potential outliers:", len(outliers))

    print(
        "Outlier percentage:",
        round(len(outliers) / len(df) * 100, 2)
    )

    if not outliers.empty:

        print(
            outliers[
                [
                    "task_type",
                    "model_name",
                    "document_size_kb",
                    TARGET
                ]
            ]
            .head(10)
            .to_string(index=False)
        )


def analyze_feature_cardinality(df):

    print_section("10. FEATURE CARDINALITY")

    unique_counts = df[FEATURES].nunique()

    print(unique_counts)

    constant_features = [
        feature
        for feature in FEATURES
        if df[feature].nunique(dropna=False) == 1
    ]

    print("\nConstant features:")

    print(constant_features)


def analyze_diagnostics(df):

    print_section("11. EXECUTION DIAGNOSTICS")

    print(
        df[DIAGNOSTICS]
        .describe()
        .round(3)
        .to_string()
    )

    print("\nRetry distribution:")

    print(
        df["actual_retries"]
        .value_counts()
        .sort_index()
    )

    print(
        "\nDiagnostic columns are excluded "
        "from prediction features."
    )


def main():

    df = load_dataset()

    inspect_dataset(df)

    check_data_quality(df)

    descriptive_statistics(df)

    analyze_target(df)

    analyze_task_types(df)

    analyze_model_types(df)

    analyze_combined_features(df)

    analyze_correlations(df)

    detect_outliers(df)

    analyze_feature_cardinality(df)

    analyze_diagnostics(df)

    print_section("EDA COMPLETED")

    print("Total records:", len(df))

    print("Candidate features:", len(FEATURES))

    print("Target:", TARGET)

    print("Dataset was not modified.")


if __name__ == "__main__":

    main()