from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.pipeline import Pipeline

from ml.features import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)


def build_preprocessor(scale_numeric=True):

    numeric_transformer = (
        StandardScaler()
        if scale_numeric
        else "passthrough"
    )

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor


def build_model_pipeline(
    estimator,
    scale_numeric=True
):

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    scale_numeric=scale_numeric
                )
            ),
            (
                "model",
                estimator
            )
        ]
    )