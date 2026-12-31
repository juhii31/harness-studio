import argparse
import csv

from pathlib import Path

from backend.agent import Agent
from backend.tool_registry import ToolRegistry

from backend.tools import (
    add,
    multiply,
    word_count
)

from backend.workload_model import (
    SimulatedWorkloadModel
)

from ml.workload_generator import WorkloadGenerator
from ml.telemetry import TelemetryCollector


def build_registry(workload):

    registry = ToolRegistry()

    if workload.task_type == "calculation":

        registry.register(
            "multiply",
            "Multiply two numbers",
            multiply
        )

        optional_tools = [
            ("word_count", "Count words", word_count),
            ("add", "Add numbers", add)
        ]

    else:

        registry.register(
            "word_count",
            "Count words",
            word_count
        )

        optional_tools = [
            ("multiply", "Multiply numbers", multiply),
            ("add", "Add numbers", add)
        ]

    for name, description, function in optional_tools[
        :workload.available_tools - 1
    ]:

        registry.register(
            name,
            description,
            function
        )

    return registry


def generate_dataset(
    count=500,
    output_path="data/execution_dataset.csv"
):

    generator = WorkloadGenerator(seed=42)

    workloads = generator.generate_batch(count)

    records = []
    failures = 0

    for index, workload in enumerate(
        workloads,
        start=1
    ):

        registry = build_registry(workload)

        model = SimulatedWorkloadModel(
            workload=workload,
            seed=index
        )

        agent = Agent(
            model=model,
            registry=registry,
            max_steps=workload.max_steps,
            max_retries=workload.max_retries,
            base_delay=workload.base_delay
        )

        try:

            agent.run(workload.prompt)

            record = TelemetryCollector.collect(
                workload,
                agent.last_trace
            )

            records.append(record)

        except Exception as e:

            failures += 1

            print(
                f"Workload {index} failed: {e}"
            )

        if index % 50 == 0 or index == count:

            print(
                f"Processed {index}/{count} workloads"
            )

    if not records:

        raise RuntimeError(
            "No successful executions recorded"
        )

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)

    print("\nDataset generation completed")
    print("Successful workloads:", len(records))
    print("Failed workloads:", failures)
    print("Total columns:", len(records[0]))
    print("Dataset saved to:", path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--count",
        type=int,
        default=500
    )

    parser.add_argument(
        "--output",
        default="data/execution_dataset.csv"
    )

    args = parser.parse_args()

    generate_dataset(
        count=args.count,
        output_path=args.output
    )