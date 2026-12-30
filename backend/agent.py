import time

from backend.agent_model import (
    BaseAgentModel,
    ToolCall,
    FinalResponse
)

from backend.tool_registry import ToolRegistry
from backend.retry import RetryPolicy, RetryStats
from backend.tracing import ExecutionTracer

from backend.checkpoint import (
    Checkpoint,
    CheckpointManager
)


class Agent:

    def __init__(
        self,
        model: BaseAgentModel,
        registry: ToolRegistry,
        max_steps: int = 10,
        max_retries: int = 3,
        base_delay: float = 1.0,
        checkpoint_manager: CheckpointManager | None = None
    ):

        if max_steps < 1:
            raise ValueError(
                "max_steps must be positive"
            )

        self.model = model
        self.registry = registry
        self.max_steps = max_steps

        self.retry_policy = RetryPolicy(
            max_retries=max_retries,
            base_delay=base_delay
        )

        self.checkpoint_manager = checkpoint_manager

        self.last_stats = RetryStats()
        self.last_trace = None
        self.last_task_id = None

    def _save_checkpoint(self, checkpoint):

        if self.checkpoint_manager is not None:

            self.checkpoint_manager.save(checkpoint)

    def run(self, prompt: str) -> str:

        tracer = ExecutionTracer()

        checkpoint = Checkpoint(
            trace_id=tracer.trace_id,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        self.last_task_id = checkpoint.task_id
        self.last_trace = tracer
        self.last_stats = RetryStats()

        tracer.record(
            "agent_started",
            step=0,
            prompt_length=len(prompt),
            prompt_word_count=len(prompt.split()),
            model_name=type(self.model).__name__,
            available_tools=len(
                self.registry.list_tools()
            ),
            max_steps=self.max_steps,
            max_retries=self.retry_policy.max_retries,
            base_delay=self.retry_policy.base_delay
        )

        self._save_checkpoint(checkpoint)

        return self._execute(checkpoint, tracer)

    def resume(self, task_id: str) -> str:

        if self.checkpoint_manager is None:

            raise RuntimeError(
                "Checkpoint manager is not configured"
            )

        checkpoint = self.checkpoint_manager.load(
            task_id
        )

        self.last_task_id = checkpoint.task_id

        self.last_stats = RetryStats(
            attempts=checkpoint.attempts,
            retries=checkpoint.retries
        )

        tracer = ExecutionTracer()

        tracer.trace_id = checkpoint.trace_id

        self.last_trace = tracer

        if checkpoint.status == "completed":

            return checkpoint.result

        tracer.record(
            "agent_resumed",
            step=checkpoint.step,
            task_id=task_id
        )

        return self._execute(checkpoint, tracer)

    def _execute(self, checkpoint, tracer) -> str:

        messages = checkpoint.messages

        previous_elapsed = checkpoint.elapsed_ms

        step = checkpoint.step

        try:

            for step in range(
                checkpoint.step + 1,
                self.max_steps + 1
            ):

                model_start = time.perf_counter()

                previous_attempts = (
                    self.last_stats.attempts
                )

                previous_retries = (
                    self.last_stats.retries
                )

                try:

                    response = self.retry_policy.execute(
                        operation=lambda: self.model.generate(
                            messages=messages,
                            tools=self.registry.list_tools()
                        ),
                        stats=self.last_stats
                    )

                except Exception as e:

                    tracer.record(
                        "model_call",
                        step=step,
                        status="failed",
                        duration_ms=(
                            time.perf_counter() - model_start
                        ) * 1000,
                        attempts=(
                            self.last_stats.attempts
                            - previous_attempts
                        ),
                        retries=(
                            self.last_stats.retries
                            - previous_retries
                        ),
                        error_type=type(e).__name__
                    )

                    raise

                tracer.record(
                    "model_call",
                    step=step,
                    duration_ms=(
                        time.perf_counter() - model_start
                    ) * 1000,
                    attempts=(
                        self.last_stats.attempts
                        - previous_attempts
                    ),
                    retries=(
                        self.last_stats.retries
                        - previous_retries
                    ),
                    response_type=type(response).__name__
                )

                if isinstance(response, FinalResponse):

                    checkpoint.step = step
                    checkpoint.status = "completed"
                    checkpoint.result = response.content

                    checkpoint.attempts = (
                        self.last_stats.attempts
                    )

                    checkpoint.retries = (
                        self.last_stats.retries
                    )

                    checkpoint.elapsed_ms = (
                        previous_elapsed
                        + tracer.elapsed_ms()
                    )

                    self._save_checkpoint(checkpoint)

                    tracer.record(
                        "agent_completed",
                        step=step,
                        duration_ms=checkpoint.elapsed_ms,
                        total_attempts=self.last_stats.attempts,
                        total_retries=self.last_stats.retries
                    )

                    return response.content

                if isinstance(response, ToolCall):

                    tool_start = time.perf_counter()

                    try:

                        result = self.registry.execute(
                            response.name,
                            **response.arguments
                        )

                    except Exception as e:

                        tracer.record(
                            "tool_execution",
                            step=step,
                            status="failed",
                            tool_name=response.name,
                            duration_ms=(
                                time.perf_counter() - tool_start
                            ) * 1000,
                            error_type=type(e).__name__
                        )

                        raise

                    tracer.record(
                        "tool_execution",
                        step=step,
                        tool_name=response.name,
                        duration_ms=(
                            time.perf_counter() - tool_start
                        ) * 1000
                    )

                    messages.append({
                        "role": "assistant",
                        "tool_call": {
                            "name": response.name,
                            "arguments": response.arguments
                        }
                    })

                    messages.append({
                        "role": "tool",
                        "name": response.name,
                        "content": str(result)
                    })

                    checkpoint.step = step

                    checkpoint.attempts = (
                        self.last_stats.attempts
                    )

                    checkpoint.retries = (
                        self.last_stats.retries
                    )

                    checkpoint.elapsed_ms = (
                        previous_elapsed
                        + tracer.elapsed_ms()
                    )

                    self._save_checkpoint(checkpoint)

                else:

                    raise TypeError(
                        "Invalid model response"
                    )

            raise RuntimeError(
                "Maximum agent steps exceeded"
            )

        except Exception as e:

            tracer.record(
                "agent_failed",
                step=step,
                status="failed",
                duration_ms=(
                    previous_elapsed
                    + tracer.elapsed_ms()
                ),
                error_type=type(e).__name__,
                total_attempts=self.last_stats.attempts,
                total_retries=self.last_stats.retries
            )

            raise