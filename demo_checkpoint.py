from backend.agent import Agent

from backend.agent_model import (
    BaseAgentModel,
    MockAgentModel,
    ToolCall
)

from backend.checkpoint import CheckpointManager
from backend.tool_registry import ToolRegistry
from backend.tools import multiply


class InterruptingModel(BaseAgentModel):

    def generate(self, messages, tools):

        if messages[-1]["role"] == "tool":

            raise RuntimeError(
                "Simulated process interruption"
            )

        return ToolCall(
            name="multiply",
            arguments={"a": 10, "b": 20}
        )


tool_calls = 0


def tracked_multiply(a, b):

    global tool_calls

    tool_calls += 1

    print("Executing multiplication tool")

    return multiply(a, b)


registry = ToolRegistry()

registry.register(
    "multiply",
    "Multiply numbers",
    tracked_multiply
)

manager = CheckpointManager()


print("PHASE 1: Start execution")
print("-" * 40)

agent = Agent(
    model=InterruptingModel(),
    registry=registry,
    checkpoint_manager=manager
)

try:

    agent.run("Multiply 10 and 20")

except RuntimeError as e:

    print("Execution interrupted:", e)


task_id = agent.last_task_id

checkpoint = manager.load(task_id)

print("Task ID:", task_id)
print("Saved step:", checkpoint.step)
print("Saved messages:", checkpoint.messages)
print("Tool executions:", tool_calls)


print("\nPHASE 2: Resume execution")
print("-" * 40)


recovered_agent = Agent(
    model=MockAgentModel(),
    registry=registry,
    checkpoint_manager=CheckpointManager()
)

result = recovered_agent.resume(task_id)

print("Final response:", result)
print("Total tool executions:", tool_calls)

checkpoint = manager.load(task_id)

print("Final status:", checkpoint.status)
print("Final step:", checkpoint.step)