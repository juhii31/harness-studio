from backend.tool_registry import ToolRegistry
from backend.tools import add, multiply, word_count


registry = ToolRegistry()

registry.register("add", "Add two numbers", add)

registry.register("multiply", "Multiply two numbers", multiply)

registry.register("word_count", "Count words in text", word_count)


print("Available tools:")

for tool in registry.list_tools():
    print(tool)

print("-" * 40)

print("Addition:", registry.execute("add", a=10, b=20))

print("Multiplication:", registry.execute("multiply", a=5, b=4))

print(
    "Word count:",
    registry.execute(
        "word_count",
        text="We are building an agent harness"
    )
)