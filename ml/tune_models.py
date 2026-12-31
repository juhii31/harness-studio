import json
import time

from pathlib import Path

import pandas as pd

from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV
)

from ml.dataset import (
    load_dataset,
    split_dataset
)

from ml.evaluation import evaluate_cross_validation

from ml.train_boosting import build_candidate_models


RANDOM_STATE = 42

OUTPUT_PATH = Path("data/model_leaderboard.csv")

CONFIG_PATH = Path("data/best_model_config.json")


def build_search_spaces():

    return {

        "DecisionTree": {

            "model__max_depth": [
                3, 5, 7, 10, None
            ],

            "model__min_samples_split": [
                2, 5, 10
            ],

            "model__min_samples_leaf": [
                1, 2, 3, 5
            ]
        },

        "RandomForest": {

            "model__n_estimators": [
                50, 100, 150, 200
            ],

            "model__max_depth": [
                5, 8, 10, 15, None
            ],

            "model__min_samples_split": [
                2, 5, 10
            ],

            "model__min_samples_leaf": [
                1, 2, 4
            ],

            "model__max_features": [
                0.6, 0.8, 1.0
            ]
        },

        "GradientBoosting": {

            "model__n_estimators": [
                50, 100, 150, 200
            ],

            "model__learning_rate": [
                0.01, 0.05, 0.1, 0.2
            ],

            "model__max_depth": [
                2, 3, 4, 5
            ],

            "model__min_samples_split": [
                2, 5, 10
            ],

            "model__min_samples_leaf": [
                1, 2, 4
            ],

            "model__subsample": [
                0.7, 0.9, 1.0
            ]
        }
    }


def tune_model(
    name,
    pipeline,
    search_space,
    X_train,
    y_train,
    n_iter=15
):

    print("\n" + "=" * 60)
    print("TUNING:", name)
    print("=" * 60)

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = RandomizedSearchCV(

        estimator=pipeline,

        param_distributions=search_space,

        n_iter=n_iter,

        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2"
        },

        refit="mae",

        cv=cv,

        random_state=RANDOM_STATE,

        n_jobs=1,

        verbose=1,

        error_score="raise",

        return_train_score=False
    )

    start_time = time.perf_counter()

    search.fit(X_train, y_train)

    tuning_time = (
        time.perf_counter() - start_time
    )

    index = search.best_index_

    results = search.cv_results_

    metrics = {

        "mae": float(
            -results["mean_test_mae"][index]
        ),

        "mae_std": float(
            results["std_test_mae"][index]
        ),

        "rmse": float(
            -results["mean_test_rmse"][index]
        ),

        "r2": float(
            results["mean_test_r2"][index]
        ),

        "tuning_time_seconds": tuning_time
    }

    print("\nBest parameters:")

    for key, value in search.best_params_.items():

        print(f"{key}: {value}")

    print("\nBest CV MAE:", round(metrics["mae"], 4))

    print("Best CV RMSE:", round(metrics["rmse"], 4))

    print("Best CV R2:", round(metrics["r2"], 4))

    print(
        "Tuning time (seconds):",
        round(tuning_time, 4)
    )

    return (
        search.best_estimator_,
        search.best_params_,
        metrics
    )


def evaluate_original_models(
    models,
    X_train,
    y_train
):

    records = []

    for name, pipeline in models.items():

        print("\nEvaluating original:", name)

        metrics = evaluate_cross_validation(
            pipeline,
            X_train,
            y_train,
            folds=5
        )

        records.append({

            "model": name,

            "configuration": "original",

            **metrics,

            "tuning_time_seconds": 0.0
        })

        print(
            "CV MAE:",
            round(metrics["mae"], 4)
        )

    return records


def save_results(
    results,
    best_parameters
):

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(
        "mae",
        ascending=True
    ).reset_index(drop=True)

    baseline_mae = leaderboard.loc[
        leaderboard["model"] == "DummyRegressor",
        "mae"
    ].iloc[0]

    if baseline_mae > 0:

        leaderboard["improvement_pct"] = (
            (baseline_mae - leaderboard["mae"])
            / baseline_mae
        ) * 100

    else:

        leaderboard["improvement_pct"] = 0.0

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    leaderboard.to_csv(
        OUTPUT_PATH,
        index=False
    )

    winner = leaderboard.iloc[0]

    winner_name = winner["model"]

    configuration = winner["configuration"]

    selected_parameters = (
        best_parameters.get(winner_name, {})
        if configuration == "tuned"
        else {}
    )

    config = {

        "model_name": winner_name,

        "configuration": configuration,

        "best_params": selected_parameters,

        "cv_mae": float(winner["mae"]),

        "cv_rmse": float(winner["rmse"]),

        "cv_r2": float(winner["r2"]),

        "random_state": RANDOM_STATE
    }

    with CONFIG_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(config, file, indent=4)

    return leaderboard, config


def main():

    df = load_dataset()

    X_train, X_test, y_train, y_test = (
        split_dataset(df)
    )

    print("Total records:", len(df))

    print("Training records:", len(X_train))

    print("Reserved test records:", len(X_test))

    models = build_candidate_models()

    search_spaces = build_search_spaces()

    results = evaluate_original_models(
        models,
        X_train,
        y_train
    )

    best_parameters = {}

    for name, search_space in search_spaces.items():

        _, params, metrics = tune_model(

            name=name,

            pipeline=models[name],

            search_space=search_space,

            X_train=X_train,

            y_train=y_train,

            n_iter=15
        )

        best_parameters[name] = params

        results.append({

            "model": name,

            "configuration": "tuned",

            **metrics
        })

    leaderboard, config = save_results(
        results,
        best_parameters
    )

    print("\n" + "=" * 60)
    print("FINAL CV MODEL LEADERBOARD")
    print("=" * 60)

    columns = [

        "model",

        "configuration",

        "mae",

        "rmse",

        "r2",

        "improvement_pct",

        "tuning_time_seconds"
    ]

    print(
        leaderboard[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nSELECTED MODEL")

    print(json.dumps(config, indent=4))

    print("\nLeaderboard saved to:", OUTPUT_PATH)

    print("Configuration saved to:", CONFIG_PATH)

    print("\nHYPERPARAMETER TUNING COMPLETED")

    print("Held-out test dataset remains unused.")


if __name__ == "__main__":

    main()