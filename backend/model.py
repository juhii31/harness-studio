from abc import ABC, abstractmethod


class BaseModel(ABC):

    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass


class MockModel(BaseModel):

    def generate(self, prompt: str) -> str:
        return f"Mock response for: {prompt}"


class FailingModel(BaseModel):

    def generate(self, prompt: str) -> str:
        raise RuntimeError("Model execution failed")


class TransientModelError(Exception):
    pass


class FlakyModel(BaseModel):

    def __init__(self):
        self.attempts = 0

    def generate(self, prompt: str) -> str:

        self.attempts += 1

        if self.attempts <= 2:
            raise TransientModelError(
                "Model temporarily unavailable"
            )

        return f"Successful response for: {prompt}"