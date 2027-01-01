from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import select, update, func

from backend.database import SessionLocal
from backend.db_models import TaskModel
from backend.task_manager import TaskRecord, TaskStatus


def utc_now():
    return datetime.now(timezone.utc)


class TaskRepository:

    def __init__(self, session_factory=SessionLocal):

        self.session_factory = session_factory

    @staticmethod
    def _to_record(task):

        return TaskRecord(

            task_id=task.task_id,

            prompt=task.prompt,

            task_type=task.task_type,

            model_name=task.model_name,

            predictor_model_name=(
                task.predictor_model_name
            ),

            predictor_model_version=(
                task.predictor_model_version
            ),

            predicted_execution_time_ms=(
                task.predicted_execution_time_ms
            ),

            actual_execution_time_ms=(
                task.actual_execution_time_ms
            ),

            prediction_error_ms=(
                task.prediction_error_ms
            ),

            status=TaskStatus(task.status),

            result=task.result,

            error=task.error,

            trace=deepcopy(task.trace),

            created_at=task.created_at.isoformat(),

            started_at=(
                task.started_at.isoformat()
                if task.started_at else None
            ),

            completed_at=(
                task.completed_at.isoformat()
                if task.completed_at else None
            )
        )

    def create_task(
        self,
        prompt,
        task_type,
        model_name,
        predicted_execution_time_ms,
        predictor_model_name,
        predictor_model_version
    ):

        with self.session_factory.begin() as session:

            task = TaskModel(

                task_id=str(uuid4()),

                prompt=prompt,

                task_type=task_type,

                model_name=model_name,

                status=TaskStatus.PENDING.value,

                predicted_execution_time_ms=(
                    predicted_execution_time_ms
                ),

                predictor_model_name=(
                    predictor_model_name
                ),

                predictor_model_version=(
                    predictor_model_version
                ),

                trace=[],

                created_at=utc_now()
            )

            session.add(task)

            session.flush()

            return self._to_record(task)

    def get_task(self, task_id):

        with self.session_factory() as session:

            task = session.get(TaskModel, task_id)

            if task is None:

                raise KeyError(
                    f"Task not found: {task_id}"
                )

            return self._to_record(task)

    def list_tasks(self):

        with self.session_factory() as session:

            statement = select(TaskModel).order_by(
                TaskModel.created_at.desc()
            )

            tasks = session.scalars(statement).all()

            return [
                self._to_record(task)
                for task in tasks
            ]

    def _transition(
        self,
        task_id,
        expected_status,
        **values
    ):

        with self.session_factory.begin() as session:

            statement = (
                update(TaskModel)
                .where(
                    TaskModel.task_id == task_id,
                    TaskModel.status == expected_status
                )
                .values(**values)
                .execution_options(
                    synchronize_session=False
                )
            )

            result = session.execute(statement)

            if result.rowcount != 1:

                task = session.get(
                    TaskModel,
                    task_id
                )

                if task is None:

                    raise KeyError(
                        f"Task not found: {task_id}"
                    )

                raise RuntimeError(
                    f"Invalid status transition: "
                    f"{task.status}"
                )

    def mark_running(self, task_id):

        self._transition(

            task_id,

            expected_status=TaskStatus.PENDING.value,

            status=TaskStatus.RUNNING.value,

            started_at=utc_now()
        )

    def mark_completed(
        self,
        task_id,
        result,
        actual_execution_time_ms,
        trace
    ):

        actual_time = round(
            actual_execution_time_ms,
            4
        )

        self._transition(

            task_id,

            expected_status=TaskStatus.RUNNING.value,

            status=TaskStatus.COMPLETED.value,

            result=result,

            actual_execution_time_ms=actual_time,

            prediction_error_ms=(
                actual_time
                - TaskModel.predicted_execution_time_ms
            ),

            trace=trace,

            completed_at=utc_now()
        )

    def mark_failed(
        self,
        task_id,
        error,
        trace=None
    ):

        self._transition(

            task_id,

            expected_status=TaskStatus.RUNNING.value,

            status=TaskStatus.FAILED.value,

            error=error,

            trace=trace or [],

            completed_at=utc_now()
        )

    def get_trace(self, task_id):

        return self.get_task(task_id).trace