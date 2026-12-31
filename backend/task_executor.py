import logging

from backend.agent import Agent

from backend.workload_model import (
    SimulatedWorkloadModel
)

from backend.task_manager import TaskManager

from backend.task_schemas import TaskRequest

from ml.workload_generator import Workload

from ml.generate_dataset import build_registry


logger = logging.getLogger(__name__)


def execute_task(
    task_id: str,
    request: TaskRequest,
    manager: TaskManager
):

    agent = None

    try:

        manager.mark_running(task_id)

    except RuntimeError:

        logger.warning(
            "Task already started: %s",
            task_id
        )

        return

    try:

        workload = Workload(

            workload_id=task_id,

            prompt=request.prompt,

            task_type=request.task_type,

            document_count=request.document_count,

            document_size_kb=request.document_size_kb,

            model_name=request.model_name,

            available_tools=request.available_tools,

            max_steps=request.max_steps,

            max_retries=request.max_retries,

            base_delay=0.01
        )

        registry = build_registry(workload)

        model = SimulatedWorkloadModel(
            workload
        )

        agent = Agent(

            model=model,

            registry=registry,

            max_steps=workload.max_steps,

            max_retries=workload.max_retries,

            base_delay=workload.base_delay
        )

        result = agent.run(
            workload.prompt
        )

        trace = agent.last_trace.to_dict()

        completed_event = next(

            event

            for event in reversed(trace)

            if event["event"] == "agent_completed"
        )

        actual_execution_time_ms = (
            completed_event["duration_ms"]
        )

        manager.mark_completed(

            task_id=task_id,

            result=result,

            actual_execution_time_ms=(
                actual_execution_time_ms
            ),

            trace=trace
        )

        logger.info(
            "Task completed: %s",
            task_id
        )

    except Exception as error:

        trace = []

        if (
            agent is not None
            and agent.last_trace is not None
        ):

            trace = agent.last_trace.to_dict()

        manager.mark_failed(

            task_id=task_id,

            error=str(error),

            trace=trace
        )

        logger.exception(
            "Task execution failed: %s",
            task_id
        )