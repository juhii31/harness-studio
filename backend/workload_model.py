import random
import time

from backend.agent_model import (
    BaseAgentModel,
    ToolCall,
    FinalResponse
)

from ml.workload_generator import Workload


class SimulatedWorkloadModel(BaseAgentModel):

    def __init__(
        self,
        workload: Workload,
        seed=42
    ):

        self.workload = workload
        self.random = random.Random(seed)

        self.model_factors = {
            "simulated_small": 1.0,
            "simulated_medium": 1.5,
            "simulated_large": 2.0
        }

    def generate(self, messages, tools):

        model_factor = self.model_factors[
            self.workload.model_name
        ]

        task_factor = {
            "calculation": 1.0,
            "summarization": 1.5,
            "analysis": 2.0
        }[self.workload.task_type]

        delay = (
            0.002
            + len(self.workload.prompt) * 0.00002
            + self.workload.document_size_kb * 0.000002
            + self.workload.available_tools * 0.0003
        )

        delay *= model_factor
        delay *= task_factor

        noise = self.random.uniform(0.8, 1.2)

        time.sleep(delay * noise)

        completed_tools = sum(
            message["role"] == "tool"
            for message in messages
        )

        required_tools = {
            "calculation": 1,
            "summarization": 2,
            "analysis": 3
        }[self.workload.task_type]

        if completed_tools >= required_tools:

            return FinalResponse(
                content="Simulated task completed"
            )

        if self.workload.task_type == "calculation":

            words = self.workload.prompt.split()

            return ToolCall(
                name="multiply",
                arguments={
                    "a": int(words[1]),
                    "b": int(words[3])
                }
            )

        return ToolCall(
            name="word_count",
            arguments={
                "text": self.workload.prompt
            }
        )