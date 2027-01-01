import os
import unittest

from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import create_engine, delete
from sqlalchemy.orm import sessionmaker

from backend.database import Base, DATABASE_URL
from backend.db_models import TaskModel
from backend.task_repository import TaskRepository
from backend.task_manager import TaskStatus


@unittest.skipUnless(
    os.getenv("RUN_DB_TESTS") == "1",
    "PostgreSQL integration tests disabled"
)
class TestTaskRepository(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        test_url = DATABASE_URL.set(
            database="harness_studio_test"
        )

        cls.engine = create_engine(
            test_url,
            pool_pre_ping=True
        )

        cls.session_factory = sessionmaker(
            bind=cls.engine,
            expire_on_commit=False
        )

        Base.metadata.create_all(cls.engine)

    @classmethod
    def tearDownClass(cls):

        cls.engine.dispose()

    def setUp(self):

        with self.session_factory.begin() as session:

            session.execute(
                delete(TaskModel)
            )

        self.repository = TaskRepository(
            self.session_factory
        )

        self.task = self.repository.create_task(

            prompt="Multiply 10 and 20",

            task_type="calculation",

            model_name="simulated_small",

            predicted_execution_time_ms=10.0,

            predictor_model_name="GradientBoosting",

            predictor_model_version="test-version"
        )

    def test_create_task(self):

        self.assertEqual(
            self.task.status,
            TaskStatus.PENDING
        )

        self.assertIsNotNone(
            self.task.task_id
        )

    def test_get_task(self):

        task = self.repository.get_task(
            self.task.task_id
        )

        self.assertEqual(
            task.prompt,
            "Multiply 10 and 20"
        )

    def test_missing_task(self):

        with self.assertRaises(KeyError):

            self.repository.get_task("missing")

    def test_list_tasks(self):

        tasks = self.repository.list_tasks()

        self.assertEqual(len(tasks), 1)

    def test_mark_running(self):

        self.repository.mark_running(
            self.task.task_id
        )

        task = self.repository.get_task(
            self.task.task_id
        )

        self.assertEqual(
            task.status,
            TaskStatus.RUNNING
        )

        self.assertIsNotNone(
            task.started_at
        )

    def test_mark_completed(self):

        self.repository.mark_running(
            self.task.task_id
        )

        self.repository.mark_completed(

            self.task.task_id,

            result="200",

            actual_execution_time_ms=12.0,

            trace=[]
        )

        task = self.repository.get_task(
            self.task.task_id
        )

        self.assertEqual(
            task.status,
            TaskStatus.COMPLETED
        )

        self.assertEqual(task.result, "200")

        self.assertEqual(
            task.actual_execution_time_ms,
            12.0
        )

    def test_prediction_error(self):

        self.repository.mark_running(
            self.task.task_id
        )

        self.repository.mark_completed(

            self.task.task_id,

            result="200",

            actual_execution_time_ms=12.0,

            trace=[]
        )

        task = self.repository.get_task(
            self.task.task_id
        )

        self.assertAlmostEqual(
            task.prediction_error_ms,
            2.0
        )

    def test_mark_failed(self):

        self.repository.mark_running(
            self.task.task_id
        )

        self.repository.mark_failed(

            self.task.task_id,

            error="Execution failed"
        )

        task = self.repository.get_task(
            self.task.task_id
        )

        self.assertEqual(
            task.status,
            TaskStatus.FAILED
        )

        self.assertEqual(
            task.error,
            "Execution failed"
        )

    def test_invalid_transition(self):

        with self.assertRaises(RuntimeError):

            self.repository.mark_completed(

                self.task.task_id,

                result="200",

                actual_execution_time_ms=10.0,

                trace=[]
            )

    def test_trace_storage(self):

        trace = [
            {
                "event": "agent_completed",
                "duration_ms": 12.0
            }
        ]

        self.repository.mark_running(
            self.task.task_id
        )

        self.repository.mark_completed(

            self.task.task_id,

            result="200",

            actual_execution_time_ms=12.0,

            trace=trace
        )

        self.assertEqual(

            self.repository.get_trace(
                self.task.task_id
            ),

            trace
        )

    def test_persistence(self):

        new_repository = TaskRepository(
            self.session_factory
        )

        task = new_repository.get_task(
            self.task.task_id
        )

        self.assertEqual(
            task.task_id,
            self.task.task_id
        )

    def test_concurrent_start(self):

        def attempt_start(_):

            try:

                self.repository.mark_running(
                    self.task.task_id
                )

                return True

            except RuntimeError:

                return False

        with ThreadPoolExecutor(
            max_workers=5
        ) as executor:

            results = list(
                executor.map(
                    attempt_start,
                    range(5)
                )
            )

        self.assertEqual(
            sum(results),
            1
        )

    def test_transaction_rollback(self):

        with self.assertRaises(RuntimeError):

            with self.session_factory.begin() as session:

                task = session.get(
                    TaskModel,
                    self.task.task_id
                )

                task.status = "running"

                session.flush()

                raise RuntimeError(
                    "Simulated transaction failure"
                )

        task = self.repository.get_task(
            self.task.task_id
        )

        self.assertEqual(
            task.status,
            TaskStatus.PENDING
        )


if __name__ == "__main__":

    unittest.main()