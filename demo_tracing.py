import json

from backend.agent import Agent
from backend.agent_model import MockAgentModel
from backend.tool_registry import ToolRegistry
from backend.tools import multiply


registry = ToolRegistry()

registry.register(
    "multiply",
    "Multiply two numbers",
    multiply
)

agent = Agent(
    model=MockAgentModel(),
    registry=registry
)

result = agent.run(
    "What is 10 multiplied by 20?"
)

print("Final response:", result)

print("\nTrace ID:", agent.last_trace.trace_id)

print("\nExecution Events:")

for event in agent.last_trace.to_dict():

    print(json.dumps(event, indent=4))

agent.last_trace.save(
    "data/traces.jsonl"
)

print("\nTrace saved to data/traces.jsonl")