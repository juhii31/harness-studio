import time
import math

from numbers import Real
from dataclasses import dataclass, asdict

import pandas as pd
import sklearn

from ml.features import (

    FEATURES,

    NUMERICAL_FEATURES,

    VALID_TASK_TYPES,

    VALID_MODEL_NAMES
)

from ml.model_store import (
    MODEL_PATH,
    load_artifact
)


@dataclass
class PredictionResult:

    predicted_execution_time_ms: float

    inference_time_ms: float

    model_name: str

    model_version: str

    data_source: str

    prediction_clipped: bool = False

    def to_dict(self):

        return asdict(self)


class LatencyPredictor:

    def __init__(self, model_path=MODEL_PATH):

        artifact = load_artifact(model_path)

        self.pipeline = artifact["pipeline"]

        self.metadata = artifact["metadata"]

        if self.metadata.get("artifact_version") != 1:

            raise ValueError(
                "Unsupported artifact version"
            )

        if self.metadata.get("features") != FEATURES:

            raise ValueError(
                "Model feature schema mismatch"
            )

        if (
            self.metadata.get("sklearn_version")
            != sklearn.__version__
        ):

            raise RuntimeError(
                "Scikit-learn version mismatch"
            )

    def validate_features(self, features):

        if not isinstance(features, dict):

            raise TypeError(
                "Features must be a dictionary"
            )

        missing = [
            feature
            for feature in FEATURES
            if feature not in features
        ]

        if missing:

            raise ValueError(
                f"Missing features: {missing}"
            )

        unexpected = set(features) - set(FEATURES)

        if unexpected:

            raise ValueError(
                f"Unexpected features: {unexpected}"
            )

        for feature in NUMERICAL_FEATURES:

            value = features[feature]

            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):

                raise ValueError(
                    f"Invalid numerical feature: {feature}"
                )

        integer_features = [

            "prompt_length",

            "prompt_word_count",

            "document_count",

            "available_tools"
        ]

        for feature in integer_features:

            if features[feature] % 1 != 0:

                raise ValueError(
                    f"{feature} must be an integer"
                )

        if features["prompt_length"] <= 0:

            raise ValueError(
                "Prompt length must be positive"
            )

        if features["prompt_word_count"] <= 0:

            raise ValueError(
                "Prompt word count must be positive"
            )

        if (
            features["prompt_word_count"]
            > features["prompt_length"]
        ):

            raise ValueError(
                "Word count exceeds prompt length"
            )

        if features["document_count"] < 0:

            raise ValueError(
                "Document count cannot be negative"
            )

        if features["document_size_kb"] < 0:

            raise ValueError(
                "Document size cannot be negative"
            )

        if features["available_tools"] < 1:

            raise ValueError(
                "At least one tool is required"
            )

        if (
            features["task_type"]
            not in VALID_TASK_TYPES
        ):

            raise ValueError("Invalid task type")

        if (
            features["model_name"]
            not in VALID_MODEL_NAMES
        ):

            raise ValueError("Invalid model name")

    def predict(self, features):

        start_time = time.perf_counter()

        self.validate_features(features)

        input_df = pd.DataFrame(
            [features],
            columns=FEATURES
        )

        raw_prediction = float(

            self.pipeline.predict(input_df)[0]
        )

        if not math.isfinite(raw_prediction):

            raise RuntimeError(
                "Model produced an invalid prediction"
            )

        # Execution time cannot be negative.

        prediction = max(0.0, raw_prediction)

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        return PredictionResult(

            predicted_execution_time_ms=round(
                prediction, 4
            ),

            inference_time_ms=round(
                inference_time, 4
            ),

            model_name=self.metadata["model_name"],

            model_version=self.metadata["model_version"],

            data_source=self.metadata["data_source"],

            prediction_clipped=raw_prediction < 0
        )

    def get_model_info(self):

        return dict(self.metadata) 