from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class FinalResponse:
    content: str


class BaseAgentModel(ABC):

    @abstractmethod
    def generate(
        self,
        messages: list[dict],
        tools: list[dict]
    ) -> ToolCall | FinalResponse:
        pass


class MockAgentModel(BaseAgentModel):

    def generate(
        self,
        messages: list[dict],
        tools: list[dict]
    ) -> ToolCall | FinalResponse:

        last_message = messages[-1]

        if last_message["role"] == "tool":

            result = last_message["content"]

            return FinalResponse(
                content=f"The answer is {result}"
            )

        return ToolCall(
            name="multiply",
            arguments={"a": 10, "b": 20}
        )