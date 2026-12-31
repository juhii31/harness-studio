import json
import hashlib
import platform

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn

from ml.dataset import (
    load_dataset,
    split_dataset,
    DATA_PATH
)

from ml.features import FEATURES, TARGET

from ml.final_evaluation import (
    load_model_config,
    reconstruct_model
)

from ml.model_store import (
    save_artifact,
    load_artifact
)


def calculate_dataset_hash(path):

    hasher = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b""
        ):

            hasher.update(chunk)

    return hasher.hexdigest()


def main():

    config = load_model_config()

    df = load_dataset()

    X_train, X_test, y_train, y_test = (
        split_dataset(df)
    )

    pipeline = reconstruct_model(config)

    print("=" * 60)
    print("MODEL PERSISTENCE")
    print("=" * 60)

    print("Selected model:", config["model_name"])

    print("Configuration:", config["configuration"])

    print("Training records:", len(X_train))

    pipeline.fit(X_train, y_train)

    metadata = {

        "artifact_version": 1,

        "model_version": str(uuid4()),

        "model_name": config["model_name"],

        "configuration": config["configuration"],

        "best_params": config["best_params"],

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "features": FEATURES,

        "target": TARGET,

        "training_records": len(X_train),

        "reserved_test_records": len(X_test),

        "data_source": "simulated",

        "dataset_sha256": calculate_dataset_hash(
            DATA_PATH
        ),

        "cv_mae": config.get("cv_mae"),

        "cv_rmse": config.get("cv_rmse"),

        "cv_r2": config.get("cv_r2"),

        "python_version": platform.python_version(),

        "sklearn_version": sklearn.__version__,

        "pandas_version": pd.__version__,

        "numpy_version": np.__version__,

        "joblib_version": joblib.__version__
    }

    artifact = {

        "pipeline": pipeline,

        "metadata": metadata
    }

    model_path = save_artifact(artifact)

    print("\nModel saved to:", model_path)

    print(
        "Model size (KB):",
        round(model_path.stat().st_size / 1024, 2)
    )

    # Verify that serialization preserves predictions.

    loaded_artifact = load_artifact(model_path)

    sample = X_train.head(5)

    original_predictions = pipeline.predict(sample)

    loaded_predictions = loaded_artifact[
        "pipeline"
    ].predict(sample)

    np.testing.assert_allclose(

        original_predictions,

        loaded_predictions
    )

    print("\nSerialization verification: PASSED")

    print("\nMODEL METADATA")

    print(json.dumps(metadata, indent=4))

    print("\nMODEL PERSISTENCE COMPLETED")


if __name__ == "__main__":

    main()