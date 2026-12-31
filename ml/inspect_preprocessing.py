import pandas as pd
import numpy as np

from ml.dataset import (
    load_dataset,
    split_dataset
)

from ml.preprocessing import build_preprocessor


def main():

    df = load_dataset()

    X_train, X_test, y_train, y_test = (
        split_dataset(df)
    )

    print("=" * 60)
    print("TRAIN-TEST SPLIT")
    print("=" * 60)

    print("Total records:", len(df))

    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    print("y_train shape:", y_train.shape)
    print("y_test shape:", y_test.shape)

    print("\nTraining task distribution:")

    print(X_train["task_type"].value_counts())

    print("\nTesting task distribution:")

    print(X_test["task_type"].value_counts())

    preprocessor = build_preprocessor(
        scale_numeric=True
    )

    # Learn preprocessing from training data only
    X_train_transformed = (
        preprocessor.fit_transform(X_train)
    )

    # Apply the same transformations to test data
    X_test_transformed = (
        preprocessor.transform(X_test)
    )

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    print("\n" + "=" * 60)
    print("PREPROCESSING RESULTS")
    print("=" * 60)

    print(
        "Transformed training shape:",
        X_train_transformed.shape
    )

    print(
        "Transformed testing shape:",
        X_test_transformed.shape
    )

    print("\nTransformed feature names:")

    for name in feature_names:

        print(name)

    transformed_df = pd.DataFrame(
        X_train_transformed,
        columns=feature_names
    )

    print("\nFirst five transformed rows:")

    print(
        transformed_df.head()
        .round(4)
        .to_string(index=False)
    )

    numeric_scaler = (
        preprocessor
        .named_transformers_["numeric"]
    )

    print("\nTraining feature means:")

    print(numeric_scaler.mean_)

    print("\nTraining feature scales:")

    print(numeric_scaler.scale_)

    print(
        "\nTraining values are finite:",
        np.isfinite(X_train_transformed).all()
    )

    print(
        "Testing values are finite:",
        np.isfinite(X_test_transformed).all()
    )

    print("\nPREPROCESSING COMPLETED")


if __name__ == "__main__":

    main()