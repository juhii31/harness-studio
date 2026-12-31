import unittest

from concurrent.futures import ThreadPoolExecutor

from backend.task_manager import (
    TaskManager,
    TaskStatus
)


class TestTaskManager(unittest.TestCase):

    def setUp(self):

        self.manager = TaskManager()

        self.task = self.manager.create_task(

            prompt="Multiply 10 and 20",

            task_type="calculation",

            model_name="simulated_small",

            predicted_execution_time_ms=100.0,

            predictor_model_name="MockPredictor",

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

        task = self.manager.get_task(
            self.task.task_id
        )

        self.assertEqual(

            task.task_id,

            self.task.task_id
        )

    def test_missing_task(self):

        with self.assertRaises(KeyError):

            self.manager.get_task("missing")

    def test_running_status(self):

        self.manager.mark_running(
            self.task.task_id
        )

        task = self.manager.get_task(
            self.task.task_id
        )

        self.assertEqual(

            task.status,

            TaskStatus.RUNNING
        )

    def test_completed_status(self):

        self.manager.mark_running(
            self.task.task_id
        )

        self.manager.mark_completed(

            self.task.task_id,

            result="200",

            actual_execution_time_ms=120.0,

            trace=[]
        )

        task = self.manager.get_task(
            self.task.task_id
        )

        self.assertEqual(

            task.status,

            TaskStatus.COMPLETED
        )

        self.assertEqual(task.result, "200")

    def test_prediction_error(self):

        self.manager.mark_running(
            self.task.task_id
        )

        self.manager.mark_completed(

            self.task.task_id,

            result="200",

            actual_execution_time_ms=120.0,

            trace=[]
        )

        task = self.manager.get_task(
            self.task.task_id
        )

        self.assertEqual(

            task.prediction_error_ms,

            20.0
        )

    def test_failed_status(self):

        self.manager.mark_running(
            self.task.task_id
        )

        self.manager.mark_failed(

            self.task.task_id,

            error="Execution failed"
        )

        task = self.manager.get_task(
            self.task.task_id
        )

        self.assertEqual(

            task.status,

            TaskStatus.FAILED
        )

    def test_invalid_transition(self):

        with self.assertRaises(RuntimeError):

            self.manager.mark_completed(

                self.task.task_id,

                result="200",

                actual_execution_time_ms=100.0,

                trace=[]
            )

    def test_list_tasks(self):

        tasks = self.manager.list_tasks()

        self.assertEqual(len(tasks), 1)

    def test_trace_storage(self):

        trace = [
            {"event": "agent_completed"}
        ]

        self.manager.mark_running(
            self.task.task_id
        )

        self.manager.mark_completed(

            self.task.task_id,

            result="200",

            actual_execution_time_ms=100.0,

            trace=trace
        )

        self.assertEqual(

            self.manager.get_trace(
                self.task.task_id
            ),

            trace
        )

    def test_snapshot_isolation(self):

        task = self.manager.get_task(
            self.task.task_id
        )

        task.result = "Modified"

        original = self.manager.get_task(
            self.task.task_id
        )

        self.assertIsNone(original.result)

    def test_concurrent_start(self):

        def attempt_start():

            try:

                self.manager.mark_running(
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

                    lambda _: attempt_start(),

                    range(5)
                )
            )

        self.assertEqual(
            sum(results),
            1
        )


if __name__ == "__main__":

    unittest.main()