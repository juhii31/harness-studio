from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split

from ml.features import FEATURES, TARGET


DATA_PATH = Path("data/cleaned_dataset.csv")

RANDOM_STATE = 42


def load_dataset(path=DATA_PATH):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    if df.empty:

        raise ValueError("Dataset is empty")

    required_columns = FEATURES + [TARGET]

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


def split_dataset(
    df,
    test_size=0.2,
    random_state=RANDOM_STATE
):

    if not 0 < test_size < 1:

        raise ValueError(
            "test_size must be between 0 and 1"
        )

    X = df[FEATURES].copy()

    y = df[TARGET].copy()

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True
    )

