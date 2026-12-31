import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import (
    KFold,
    cross_validate
)


def calculate_metrics(y_true, y_pred):

    return {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "r2": float(
            r2_score(y_true, y_pred)
        )
    }


def evaluate_cross_validation(
    pipeline,
    X,
    y,
    folds=5
):

    cv = KFold(
        n_splits=folds,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2"
    }

    results = cross_validate(
        estimator=pipeline,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    mae_scores = -results["test_mae"]

    rmse_scores = -results["test_rmse"]

    r2_scores = results["test_r2"]

    return {
        "mae": float(mae_scores.mean()),

        "mae_std": float(mae_scores.std()),

        "rmse": float(rmse_scores.mean()),

        "rmse_std": float(rmse_scores.std()),

        "r2": float(r2_scores.mean()),

        "r2_std": float(r2_scores.std()),

        "fit_time_ms": float(
            results["fit_time"].mean() * 1000
        )
    }