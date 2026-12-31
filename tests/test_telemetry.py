import csv
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from backend.agent import Agent
from backend.workload_model import SimulatedWorkloadModel

from ml.workload_generator import WorkloadGenerator
from ml.telemetry import TelemetryCollector

from ml.generate_dataset import (
    build_registry,
    generate_dataset
)


class TestTelemetry(unittest.TestCase):

    def setUp(self):

        self.generator = WorkloadGenerator(seed=42)

    def test_batch_size(self):

        workloads = self.generator.generate_batch(10)

        self.assertEqual(len(workloads), 10)

    def test_invalid_batch_size(self):

        with self.assertRaises(ValueError):

            self.generator.generate_batch(0)

    def test_unique_workload_ids(self):

        workloads = self.generator.generate_batch(10)

        ids = {
            workload.workload_id
            for workload in workloads
        }

        self.assertEqual(len(ids), 10)

    def test_registry_size(self):

        workloads = self.generator.generate_batch(10)

        for workload in workloads:

            registry = build_registry(workload)

            self.assertEqual(
                len(registry.list_tools()),
                workload.available_tools
            )

    def test_telemetry_collection(self):

        workload = self.generator.generate()

        registry = build_registry(workload)

        agent = Agent(
            model=SimulatedWorkloadModel(workload),
            registry=registry,
            max_steps=workload.max_steps,
            max_retries=workload.max_retries,
            base_delay=workload.base_delay
        )

        agent.run(workload.prompt)

        record = TelemetryCollector.collect(
            workload,
            agent.last_trace
        )

        self.assertGreater(
            record["execution_time_ms"],
            0
        )

        self.assertEqual(
            record["data_source"],
            "simulated"
        )

        self.assertEqual(
            record["task_type"],
            workload.task_type
        )

        self.assertEqual(len(record), 18)

    def test_csv_generation(self):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "test_dataset.csv"

            generate_dataset(
                count=3,
                output_path=path
            )

            self.assertTrue(path.exists())

            with path.open(
                encoding="utf-8",
                newline=""
            ) as file:

                rows = list(csv.DictReader(file))

            self.assertEqual(len(rows), 3)

            self.assertEqual(len(rows[0]), 18)


if __name__ == "__main__":
    unittest.main()