from backend.agent import Agent

from backend.agent_model import (
    BaseAgentModel,
    ToolCall,
    FinalResponse
)

from backend.model import TransientModelError
from backend.tool_registry import ToolRegistry
from backend.tools import multiply


class FlakyAgentModel(BaseAgentModel):

    def __init__(self):

        self.failures = 0

    def generate(self, messages, tools):

        last_message = messages[-1]

        if last_message["role"] == "tool":

            if self.failures < 2:

                self.failures += 1

                raise TransientModelError(
                    "Model temporarily unavailable"
                )

            return FinalResponse(
                content=(
                    f"The answer is {last_message['content']}"
                )
            )

        return ToolCall(
            name="multiply",
            arguments={"a": 10, "b": 20}
        )


registry = ToolRegistry()

registry.register(
    "multiply",
    "Multiply two numbers",
    multiply
)

agent = Agent(
    model=FlakyAgentModel(),
    registry=registry,
    max_steps=10,
    max_retries=3,
    base_delay=1.0
)

result = agent.run(
    "What is 10 multiplied by 20?"
)

print("-" * 40)

print("Final response:", result)
print("Model attempts:", agent.last_stats.attempts)
print("Total retries:", agent.last_stats.retries)