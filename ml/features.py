TARGET = "execution_time_ms"

NUMERICAL_FEATURES = [
    "prompt_length",
    "prompt_word_count",
    "document_count",
    "document_size_kb",
    "available_tools"
]

CATEGORICAL_FEATURES = [
    "task_type",
    "model_name"
]

FEATURES = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
)

METADATA_COLUMNS = [
    "workload_id",
    "trace_id",
    "data_source"
]

LEAKAGE_COLUMNS = [
    "actual_model_calls",
    "actual_tool_calls",
    "actual_retries",
    "actual_steps"
]

EXCLUDED_FEATURES = [
    "max_steps",
    "max_retries",
    "base_delay"
]

VALID_TASK_TYPES = {
    "calculation",
    "summarization",
    "analysis"
}

VALID_MODEL_NAMES = {
    "simulated_small",
    "simulated_medium",
    "simulated_large"
}