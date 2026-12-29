from dataclasses import dataclass
from typing import Callable, Any


@dataclass
class Tool:
    name: str
    description: str
    function: Callable[..., Any]


class ToolRegistry:

    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        function: Callable[..., Any]
    ) -> None:

        if name in self.tools:
            raise ValueError(f"Tool '{name}' already exists")

        self.tools[name] = Tool(
            name=name,
            description=description,
            function=function
        )

    def get(self, name: str) -> Tool:

        if name not in self.tools:
            raise KeyError(f"Tool '{name}' not found")

        return self.tools[name]

    def execute(self, name: str, **kwargs) -> Any:

        tool = self.get(name)

        return tool.function(**kwargs)

    def list_tools(self) -> list[dict]:

        return [
            {
                "name": tool.name,
                "description": tool.description
            }
            for tool in self.tools.values()
        ]