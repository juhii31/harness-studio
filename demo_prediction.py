import json

from ml.predictor import LatencyPredictor


def main():

    predictor = LatencyPredictor()

    workloads = [

        {

            "prompt_length": 18,

            "prompt_word_count": 4,

            "document_count": 0,

            "document_size_kb": 0.0,

            "available_tools": 1,

            "task_type": "calculation",

            "model_name": "simulated_small"
        },

        {

            "prompt_length": 55,

            "prompt_word_count": 9,

            "document_count": 10,

            "document_size_kb": 500.0,

            "available_tools": 2,

            "task_type": "summarization",

            "model_name": "simulated_medium"
        },

        {

            "prompt_length": 90,

            "prompt_word_count": 15,

            "document_count": 50,

            "document_size_kb": 5000.0,

            "available_tools": 3,

            "task_type": "analysis",

            "model_name": "simulated_large"
        }
    ]

    print("=" * 60)
    print("AGENT LATENCY PREDICTION SERVICE")
    print("=" * 60)

    for index, workload in enumerate(
        workloads,
        start=1
    ):

        print(f"\nWORKLOAD {index}")

        print(
            "Task type:",
            workload["task_type"]
        )

        print(
            "Model:",
            workload["model_name"]
        )

        result = predictor.predict(workload)

        print(
            json.dumps(
                result.to_dict(),
                indent=4
            )
        )

    print("\nPREDICTION SERVICE COMPLETED")


if __name__ == "__main__":

    main()