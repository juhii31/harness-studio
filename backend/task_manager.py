from copy import deepcopy
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from threading import RLock
from uuid import uuid4


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


class TaskStatus(str, Enum):

    PENDING = "pending"

    RUNNING = "running"

    COMPLETED = "completed"

    FAILED = "failed"


@dataclass
class TaskRecord:

    prompt: str

    task_type: str

    model_name: str

    predictor_model_name: str

    predictor_model_version: str

    predicted_execution_time_ms: float

    task_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    status: TaskStatus = TaskStatus.PENDING

    actual_execution_time_ms: float | None = None

    prediction_error_ms: float | None = None

    result: str | None = None

    error: str | None = None

    created_at: str = field(
        default_factory=utc_now
    )

    started_at: str | None = None

    completed_at: str | None = None

    trace: list[dict] = field(
        default_factory=list
    )

    def to_dict(self):

        data = asdict(self)

        data["status"] = self.status.value

        data.pop("trace", None)

        return data


class TaskManager:

    def __init__(self):

        self._tasks = {}

        self._lock = RLock()

    def _get_task(self, task_id):

        if task_id not in self._tasks:

            raise KeyError(
                f"Task not found: {task_id}"
            )

        return self._tasks[task_id]

    def create_task(
        self,
        prompt,
        task_type,
        model_name,
        predicted_execution_time_ms,
        predictor_model_name,
        predictor_model_version
    ):

        task = TaskRecord(

            prompt=prompt,

            task_type=task_type,

            model_name=model_name,

            predicted_execution_time_ms=(
                predicted_execution_time_ms
            ),

            predictor_model_name=predictor_model_name,

            predictor_model_version=predictor_model_version
        )

        with self._lock:

            self._tasks[task.task_id] = task

            return deepcopy(task)

    def get_task(self, task_id):

        with self._lock:

            return deepcopy(
                self._get_task(task_id)
            )

    def list_tasks(self):

        with self._lock:

            return deepcopy(
                list(self._tasks.values())
            )

    def mark_running(self, task_id):

        with self._lock:

            task = self._get_task(task_id)

            if task.status != TaskStatus.PENDING:

                raise RuntimeError(
                    "Only pending tasks can start"
                )

            task.status = TaskStatus.RUNNING

            task.started_at = utc_now()

    def mark_completed(
        self,
        task_id,
        result,
        actual_execution_time_ms,
        trace
    ):

        with self._lock:

            task = self._get_task(task_id)

            if task.status != TaskStatus.RUNNING:

                raise RuntimeError(
                    "Only running tasks can complete"
                )

            task.status = TaskStatus.COMPLETED

            task.result = result

            task.actual_execution_time_ms = round(
                actual_execution_time_ms,
                4
            )

            task.prediction_error_ms = round(

                actual_execution_time_ms
                - task.predicted_execution_time_ms,

                4
            )

            task.trace = deepcopy(trace)

            task.completed_at = utc_now()

    def mark_failed(
        self,
        task_id,
        error,
        trace=None
    ):

        with self._lock:

            task = self._get_task(task_id)

            if task.status != TaskStatus.RUNNING:

                raise RuntimeError(
                    "Only running tasks can fail"
                )

            task.status = TaskStatus.FAILED

            task.error = error

            task.trace = deepcopy(trace or [])

            task.completed_at = utc_now()

    def get_trace(self, task_id):

        with self._lock:

            task = self._get_task(task_id)

            return deepcopy(task.trace)