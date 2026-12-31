import time

import pandas as pd
import numpy as np

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from ml.dataset import (
    load_dataset,
    split_dataset
)

from ml.preprocessing import build_model_pipeline

from ml.evaluation import (
    evaluate_cross_validation
)


def build_models():

    return {
        "DummyRegressor": build_model_pipeline(
            estimator=DummyRegressor(
                strategy="mean"
            ),
            scale_numeric=False
        ),

        "LinearRegression": build_model_pipeline(
            estimator=LinearRegression(),
            scale_numeric=True
        )
    }


def train_models(X_train, y_train):

    models = build_models()

    trained_models = {}

    results = []

    for name, pipeline in models.items():

        print("\n" + "=" * 60)
        print("TRAINING:", name)
        print("=" * 60)

        cv_metrics = evaluate_cross_validation(
            pipeline,
            X_train,
            y_train,
            folds=5
        )

        start_time = time.perf_counter()

        pipeline.fit(
            X_train,
            y_train
        )

        training_time = (
            time.perf_counter() - start_time
        ) * 1000

        trained_models[name] = pipeline

        result = {
            "model": name,
            **cv_metrics,
            "training_time_ms": training_time
        }

        results.append(result)

        print(
            "CV MAE:",
            round(cv_metrics["mae"], 4)
        )

        print(
            "CV RMSE:",
            round(cv_metrics["rmse"], 4)
        )

        print(
            "CV R2:",
            round(cv_metrics["r2"], 4)
        )

        print(
            "Training time (ms):",
            round(training_time, 4)
        )

    return trained_models, pd.DataFrame(results)


def compare_models(results):

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    columns = [
        "model",
        "mae",
        "mae_std",
        "rmse",
        "r2",
        "training_time_ms"
    ]

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    baseline_mae = results.loc[
        results["model"] == "DummyRegressor",
        "mae"
    ].iloc[0]

    linear_mae = results.loc[
        results["model"] == "LinearRegression",
        "mae"
    ].iloc[0]

    if baseline_mae > 0:

        improvement = (
            (baseline_mae - linear_mae)
            / baseline_mae
        ) * 100

        print(
            "\nLinear Regression MAE improvement:",
            f"{improvement:.2f}%"
        )

    best_model = results.loc[
        results["mae"].idxmin(),
        "model"
    ]

    print(
        "Best model so far:",
        best_model
    )


def inspect_coefficients(pipeline):

    print("\n" + "=" * 60)
    print("LINEAR REGRESSION COEFFICIENTS")
    print("=" * 60)

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    model = pipeline.named_steps["model"]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    coefficients = pd.DataFrame({
        "feature": feature_names,
        "coefficient": model.coef_
    })

    coefficients["absolute_coefficient"] = (
        coefficients["coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
        "absolute_coefficient",
        ascending=False
    )

    print(
        coefficients
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nIntercept:",
        round(float(model.intercept_), 4)
    )


def demonstrate_prediction(models):

    print("\n" + "=" * 60)
    print("SAMPLE WORKLOAD PREDICTION")
    print("=" * 60)

    sample = pd.DataFrame([{
        "prompt_length": 90,
        "prompt_word_count": 15,
        "document_count": 20,
        "document_size_kb": 1500.0,
        "available_tools": 3,
        "task_type": "analysis",
        "model_name": "simulated_medium"
    }])

    print(sample.to_string(index=False))

    for name, pipeline in models.items():

        prediction = float(
            pipeline.predict(sample)[0]
        )

        if not np.isfinite(prediction):

            raise ValueError(
                "Invalid prediction"
            )

        print(
            f"\n{name}: "
            f"{prediction:.4f} ms"
        )


def main():

    df = load_dataset()

    X_train, X_test, y_train, y_test = (
        split_dataset(df)
    )

    print("Total records:", len(df))

    print("Training records:", len(X_train))

    print("Reserved test records:", len(X_test))

    trained_models, results = train_models(
        X_train,
        y_train
    )

    compare_models(results)

    inspect_coefficients(
        trained_models["LinearRegression"]
    )

    demonstrate_prediction(trained_models)

    print("\nTRAINING COMPLETED")

    print(
        "Held-out test dataset was not used "
        "for model fitting or evaluation."
    )


if __name__ == "__main__":

    main()