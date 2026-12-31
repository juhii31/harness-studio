from sklearn.ensemble import GradientBoostingRegressor

from ml.dataset import load_dataset, split_dataset

from ml.preprocessing import build_model_pipeline

from ml.evaluation import evaluate_cross_validation

from ml.train_trees import build_all_models


def build_boosting_model():

    return build_model_pipeline(
        estimator=GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            min_samples_split=5,
            min_samples_leaf=3,
            subsample=0.9,
            random_state=42
        ),
        scale_numeric=False
    )


def build_candidate_models():

    models = build_all_models()

    models["GradientBoosting"] = (
        build_boosting_model()
    )

    return models


def main():

    df = load_dataset()

    X_train, X_test, y_train, y_test = (
        split_dataset(df)
    )

    pipeline = build_boosting_model()

    print("=" * 60)
    print("GRADIENT BOOSTING TRAINING")
    print("=" * 60)

    print("Training records:", len(X_train))

    print("Reserved test records:", len(X_test))

    metrics = evaluate_cross_validation(
        pipeline,
        X_train,
        y_train,
        folds=5
    )

    pipeline.fit(X_train, y_train)

    print("\nCV MAE:", round(metrics["mae"], 4))

    print("CV RMSE:", round(metrics["rmse"], 4))

    print("CV R2:", round(metrics["r2"], 4))

    model = pipeline.named_steps["model"]

    print("\nNumber of trees:", model.n_estimators_)

    print("Learning rate:", model.learning_rate)

    print("Maximum tree depth:", model.max_depth)

    print("\nGRADIENT BOOSTING COMPLETED")


if __name__ == "__main__":

    main()