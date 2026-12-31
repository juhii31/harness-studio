from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    model_validator
)


class PredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    prompt_length: int = Field(gt=0)

    prompt_word_count: int = Field(gt=0)

    document_count: int = Field(ge=0)

    document_size_kb: float = Field(ge=0)

    available_tools: int = Field(ge=1)

    task_type: Literal[
        "calculation",
        "summarization",
        "analysis"
    ]

    model_name: Literal[
        "simulated_small",
        "simulated_medium",
        "simulated_large"
    ]

    @model_validator(mode="after")
    def validate_prompt(self):

        if self.prompt_word_count > self.prompt_length:

            raise ValueError(
                "Word count cannot exceed prompt length"
            )

        return self


class PredictionResponse(BaseModel):

    predicted_execution_time_ms: float

    inference_time_ms: float

    model_name: str

    model_version: str

    data_source: str

    prediction_clipped: bool


class HealthResponse(BaseModel):

    status: str

    service: str

    model_loaded: bool