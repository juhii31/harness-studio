from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator
)


class TaskRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    prompt: str = Field(
        min_length=1,
        max_length=10000
    )

    task_type: Literal[
        "calculation",
        "summarization",
        "analysis"
    ]

    model_name: Literal[
        "simulated_small",
        "simulated_medium",
        "simulated_large"
    ] = "simulated_medium"

    document_count: int = Field(
        default=0,
        ge=0
    )

    document_size_kb: float = Field(
        default=0.0,
        ge=0
    )

    available_tools: int = Field(
        default=3,
        ge=1,
        le=3
    )

    max_steps: int = Field(
        default=10,
        ge=4,
        le=20
    )

    max_retries: int = Field(
        default=3,
        ge=0,
        le=5
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value):

        value = value.strip()

        if not value:

            raise ValueError(
                "Prompt cannot be empty"
            )

        return value

    def prediction_features(self):

        return {

            "prompt_length": len(self.prompt),

            "prompt_word_count": len(
                self.prompt.split()
            ),

            "document_count": self.document_count,

            "document_size_kb": self.document_size_kb,

            "available_tools": self.available_tools,

            "task_type": self.task_type,

            "model_name": self.model_name
        }


class TaskResponse(BaseModel):

    task_id: str

    status: str

    prompt: str

    task_type: str

    model_name: str

    predictor_model_name: str

    predictor_model_version: str

    predicted_execution_time_ms: float

    actual_execution_time_ms: float | None = None

    prediction_error_ms: float | None = None

    result: str | None = None

    error: str | None = None

    created_at: str

    started_at: str | None = None

    completed_at: str | None = None


class TaskResultResponse(BaseModel):

    task_id: str

    status: str

    result: str

    predicted_execution_time_ms: float

    actual_execution_time_ms: float

    prediction_error_ms: float