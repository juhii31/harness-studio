import os
import tempfile

from pathlib import Path

import joblib

from sklearn.utils.validation import check_is_fitted


MODEL_PATH = Path("models/latency_predictor.joblib")


def save_artifact(artifact, path=MODEL_PATH):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            suffix=".joblib",
            delete=False
        ) as file:

            temp_path = Path(file.name)

        joblib.dump(
            artifact,
            temp_path,
            compress=3
        )

        os.replace(temp_path, path)

    finally:

        if temp_path is not None:

            temp_path.unlink(missing_ok=True)

    return path


def load_artifact(path=MODEL_PATH):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            f"Model artifact not found: {path}"
        )

    artifact = joblib.load(path)

    if not isinstance(artifact, dict):

        raise ValueError("Invalid model artifact")

    required_keys = [
        "pipeline",
        "metadata"
    ]

    for key in required_keys:

        if key not in artifact:

            raise ValueError(
                f"Missing artifact key: {key}"
            )

    check_is_fitted(artifact["pipeline"])

    return artifact