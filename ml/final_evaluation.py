import json
import time

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

from ml.dataset import load_dataset, split_dataset

from ml.features import FEATURES

from ml.evaluation import calculate_metrics

from ml.train_boosting import build_candidate_models


CONFIG_PATH = Path("data/best_model_config.json")

REPORT_PATH = Path("data/final_evaluation.json")

PREDICTIONS_PATH = Path("data/test_predictions.csv")

IMPORTANCE_PATH = Path("data/permutation_importance.csv")

GROUP_METRICS_PATH = Path("data/group_metrics.csv")


def load_model_config(path=CONFIG_PATH):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            "Model configuration not found. "
            "Run python -m ml.tune_models first."
        )

    with path.open("r", encoding="utf-8") as file:

        config = json.load(file)

    required_keys = [
        "model_name",
        "configuration",
        "best_params"
    ]

    for key in required_keys:

        if key not in config:

            raise ValueError(
                f"Missing configuration key: {key}"
            )

    return config


def reconstruct_model(config):

    models = build_candidate_models()

    model_name = config["model_name"]

    if model_name not in models:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    pipeline = models[model_name]

    pipeline.set_params(
        **config["best_params"]
    )

    return pipeline


def build_prediction_report(
    X_test,
    y_test,
    predictions
):

    report = X_test.reset_index(
        drop=True
    ).copy()

    report["actual_ms"] = np.asarray(y_test)

    report["predicted_ms"] = predictions

    report["residual_ms"] = (
        report["actual_ms"]
        - report["predicted_ms"]
    )

    report["absolute_error_ms"] = (
        report["residual_ms"].abs()
    )

    report["percentage_error"] = (
        report["absolute_error_ms"]
        / report["actual_ms"]
    ) * 100

    return report


def analyze_residuals(report):

    residuals = report["residual_ms"]

    absolute_errors = report[
        "absolute_error_ms"
    ]

    return {

        "mean_residual_ms": float(
            residuals.mean()
        ),

        "median_residual_ms": float(
            residuals.median()
        ),

        "residual_std_ms": float(
            residuals.std(ddof=0)
        ),

        "max_absolute_error_ms": float(
            absolute_errors.max()
        ),

        "p50_absolute_error_ms": float(
            absolute_errors.quantile(0.50)
        ),

        "p90_absolute_error_ms": float(
            absolute_errors.quantile(0.90)
        ),

        "p95_absolute_error_ms": float(
            absolute_errors.quantile(0.95)
        ),

        "underprediction_count": int(
            (residuals > 0).sum()
        ),

        "overprediction_count": int(
            (residuals < 0).sum()
        ),

        "exact_prediction_count": int(
            (residuals == 0).sum()
        ),

        "negative_prediction_count": int(
            (report["predicted_ms"] < 0).sum()
        ),

        "mape_pct": float(
            report["percentage_error"].mean()
        )
    }


def evaluate_groups(report, group_column):

    results = []

    for group_name, group in report.groupby(
        group_column
    ):

        metrics = calculate_metrics(

            group["actual_ms"],

            group["predicted_ms"]
        )

        if (
            len(group) < 2
            or group["actual_ms"].nunique() < 2
        ):

            metrics["r2"] = None

        results.append({

            "group_type": group_column,

            "group_name": group_name,

            "records": len(group),

            **metrics,

            "mean_actual_ms": float(
                group["actual_ms"].mean()
            ),

            "mean_predicted_ms": float(
                group["predicted_ms"].mean()
            )
        })

    return pd.DataFrame(results)


def calculate_permutation_importance(
    pipeline,
    X_train,
    y_train
):

    cv = KFold(

        n_splits=5,

        shuffle=True,

        random_state=42
    )

    fold_importances = []

    for train_index, val_index in cv.split(
        X_train
    ):

        estimator = clone(pipeline)

        X_fold_train = X_train.iloc[
            train_index
        ]

        y_fold_train = y_train.iloc[
            train_index
        ]

        X_fold_val = X_train.iloc[
            val_index
        ]

        y_fold_val = y_train.iloc[
            val_index
        ]

        estimator.fit(
            X_fold_train,
            y_fold_train
        )

        result = permutation_importance(

            estimator,

            X_fold_val,

            y_fold_val,

            scoring="neg_mean_absolute_error",

            n_repeats=10,

            random_state=42,

            n_jobs=1
        )

        fold_importances.append(
            result.importances
        )

    all_importances = np.concatenate(
        fold_importances,
        axis=1
    )

    importance_df = pd.DataFrame({

        "feature": FEATURES,

        "importance_mean_ms": (
            all_importances.mean(axis=1)
        ),

        "importance_std_ms": (
            all_importances.std(axis=1)
        )
    })

    return importance_df.sort_values(

        "importance_mean_ms",

        ascending=False

    ).reset_index(drop=True)


def save_evaluation(
    evaluation,
    predictions,
    importance,
    group_metrics
):

    REPORT_PATH.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evaluation,
            file,
            indent=4,
            allow_nan=False
        )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    importance.to_csv(
        IMPORTANCE_PATH,
        index=False
    )

    group_metrics.to_csv(
        GROUP_METRICS_PATH,
        index=False
    )


def main():

    config = load_model_config()

    df = load_dataset()

    X_train, X_test, y_train, y_test = (
        split_dataset(df)
    )

    pipeline = reconstruct_model(config)

    print("=" * 60)
    print("FINAL MODEL EVALUATION")
    print("=" * 60)

    print("Selected model:", config["model_name"])

    print("Configuration:", config["configuration"])

    print("Training records:", len(X_train))

    print("Testing records:", len(X_test))

    start_time = time.perf_counter()

    pipeline.fit(X_train, y_train)

    training_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    start_time = time.perf_counter()

    predictions = pipeline.predict(X_test)

    inference_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    if not np.isfinite(predictions).all():

        raise ValueError(
            "Non-finite predictions detected"
        )

    metrics = calculate_metrics(
        y_test,
        predictions
    )

    print("\nFINAL TEST METRICS")

    for key, value in metrics.items():

        print(
            f"{key.upper()}: {value:.4f}"
        )

    print(
        "\nTraining time (ms):",
        round(training_time_ms, 4)
    )

    print(
        "Batch inference time (ms):",
        round(inference_time_ms, 4)
    )

    print(
        "Amortized inference time per record (ms):",
        round(
            inference_time_ms / len(X_test),
            4
        )
    )

    report = build_prediction_report(

        X_test,

        y_test,

        predictions
    )

    residual_metrics = analyze_residuals(
        report
    )

    print("\n" + "=" * 60)
    print("RESIDUAL ANALYSIS")
    print("=" * 60)

    for key, value in residual_metrics.items():

        print(
            f"{key}: {value:.4f}"
        )

    task_metrics = evaluate_groups(
        report,
        "task_type"
    )

    model_metrics = evaluate_groups(
        report,
        "model_name"
    )

    group_metrics = pd.concat(

        [task_metrics, model_metrics],

        ignore_index=True
    )

    print("\n" + "=" * 60)
    print("TASK-WISE EVALUATION")
    print("=" * 60)

    print(
        task_metrics.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("MODEL-WISE EVALUATION")
    print("=" * 60)

    print(
        model_metrics.round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("TOP 10 PREDICTION ERRORS")
    print("=" * 60)

    worst_predictions = report.nlargest(

        10,

        "absolute_error_ms"
    )

    columns = [

        "task_type",

        "model_name",

        "actual_ms",

        "predicted_ms",

        "absolute_error_ms"
    ]

    print(
        worst_predictions[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("PERMUTATION IMPORTANCE")
    print("=" * 60)

    importance = calculate_permutation_importance(

        pipeline,

        X_train,

        y_train
    )

    print(
        importance.round(4)
        .to_string(index=False)
    )

    evaluation = {

        "model_name": config["model_name"],

        "configuration": config["configuration"],

        "data_source": "simulated",

        "training_records": len(X_train),

        "testing_records": len(X_test),

        "cv_mae": config.get("cv_mae"),

        "cv_rmse": config.get("cv_rmse"),

        "cv_r2": config.get("cv_r2"),

        "test_metrics": metrics,

        "residual_metrics": residual_metrics,

        "training_time_ms": training_time_ms,

        "batch_inference_time_ms": inference_time_ms,

        "amortized_inference_time_ms": (
            inference_time_ms / len(X_test)
        )
    }

    save_evaluation(

        evaluation,

        report,

        importance,

        group_metrics
    )

    print("\nFINAL EVALUATION COMPLETED")

    print("Report saved to:", REPORT_PATH)

    print("Predictions saved to:", PREDICTIONS_PATH)

    print("Importance saved to:", IMPORTANCE_PATH)

    print("Group metrics saved to:", GROUP_METRICS_PATH)


if __name__ == "__main__":

    main()