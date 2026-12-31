from backend.tracing import ExecutionTracer
from ml.workload_generator import Workload


class TelemetryCollector:

    @staticmethod
    def collect(
        workload: Workload,
        tracer: ExecutionTracer
    ) -> dict:

        events = tracer.to_dict()

        completed_events = [
            event
            for event in events
            if event["event"] == "agent_completed"
        ]

        if not completed_events:

            raise ValueError(
                "Execution did not complete"
            )

        completed = completed_events[-1]

        model_calls = [
            event
            for event in events
            if event["event"] == "model_call"
        ]

        tool_calls = [
            event
            for event in events
            if event["event"] == "tool_execution"
        ]

        return {

            # Metadata
            "workload_id": workload.workload_id,
            "trace_id": tracer.trace_id,
            "data_source": "simulated",

            # Pre-execution features
            "prompt_length": len(workload.prompt),

            "prompt_word_count": len(
                workload.prompt.split()
            ),

            "task_type": workload.task_type,

            "document_count": workload.document_count,

            "document_size_kb": workload.document_size_kb,

            "model_name": workload.model_name,

            "available_tools": workload.available_tools,

            "max_steps": workload.max_steps,

            "max_retries": workload.max_retries,

            "base_delay": workload.base_delay,

            # Post-execution diagnostics
            "actual_model_calls": len(model_calls),

            "actual_tool_calls": len(tool_calls),

            "actual_retries": completed[
                "metadata"
            ]["total_retries"],

            "actual_steps": completed["step"],

            # Target variable
            "execution_time_ms": round(
                completed["duration_ms"],
                4
            )
        }