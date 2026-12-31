import time

import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from ml.dataset import (
    load_dataset,
    split_dataset
)

from ml.preprocessing import build_model_pipeline

from ml.evaluation import evaluate_cross_validation

from ml.train_baseline import (
    build_models as build_baseline_models
)


def build_tree_models():

    return {

        "DecisionTree": build_model_pipeline(
            estimator=DecisionTreeRegressor(
                max_depth=6,
                min_samples_split=5,
                min_samples_leaf=3,
                random_state=42
            ),
            scale_numeric=False
        ),

        "RandomForest": build_model_pipeline(
            estimator=RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features=0.8,
                random_state=42,
                n_jobs=1
            ),
            scale_numeric=False
        )
    }


def build_all_models():

    models = build_baseline_models()

    models.update(build_tree_models())

    return models


def train_models(X_train, y_train):

    models = build_all_models()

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

        pipeline.fit(X_train, y_train)

        training_time = (
            time.perf_counter() - start_time
        ) * 1000

        trained_models[name] = pipeline

        results.append({
            "model": name,
            **cv_metrics,
            "training_time_ms": training_time
        })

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
    print("MODEL LEADERBOARD")
    print("=" * 60)

    results = results.copy()

    baseline_mae = results.loc[
        results["model"] == "DummyRegressor",
        "mae"
    ].iloc[0]

    if baseline_mae > 0:

        results["improvement_pct"] = (
            (baseline_mae - results["mae"])
            / baseline_mae
        ) * 100

    else:

        results["improvement_pct"] = np.nan

    results = results.sort_values(
        "mae",
        ascending=True
    )

    columns = [
        "model",
        "mae",
        "mae_std",
        "rmse",
        "r2",
        "improvement_pct",
        "training_time_ms"
    ]

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    best_model = results.iloc[0]

    print("\nBest model:", best_model["model"])

    print(
        "Best CV MAE:",
        round(best_model["mae"], 4)
    )

    return results


def inspect_feature_importance(
    pipeline,
    model_name
):

    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE:", model_name)
    print("=" * 60)

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    model = pipeline.named_steps["model"]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    )

    print(
        importance_df
        .round(4)
        .to_string(index=False)
    )

    return importance_df


def inspect_tree_structure(models):

    print("\n" + "=" * 60)
    print("TREE STRUCTURE")
    print("=" * 60)

    tree = models[
        "DecisionTree"
    ].named_steps["model"]

    print("Decision Tree depth:", tree.get_depth())

    print("Decision Tree leaves:", tree.get_n_leaves())

    forest = models[
        "RandomForest"
    ].named_steps["model"]

    depths = [
        estimator.get_depth()
        for estimator in forest.estimators_
    ]

    print("Random Forest trees:", len(depths))

    print(
        "Average tree depth:",
        round(np.mean(depths), 2)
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
                f"Invalid prediction from {name}"
            )

        print(
            f"{name}: {prediction:.4f} ms"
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

    inspect_feature_importance(
        trained_models["DecisionTree"],
        "DecisionTree"
    )

    inspect_feature_importance(
        trained_models["RandomForest"],
        "RandomForest"
    )

    inspect_tree_structure(trained_models)

    demonstrate_prediction(trained_models)

    print("\nTREE MODEL TRAINING COMPLETED")

    print(
        "Held-out test dataset remains unused "
        "for model fitting and evaluation."
    )


if __name__ == "__main__":

    main()