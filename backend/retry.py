import time

from dataclasses import dataclass
from typing import Callable, TypeVar

from backend.model import TransientModelError


T = TypeVar("T")


@dataclass
class RetryStats:

    attempts: int = 0
    retries: int = 0


class RetryPolicy:

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0
    ):

        if max_retries < 0 or base_delay < 0:
            raise ValueError(
                "Retry settings cannot be negative"
            )

        self.max_retries = max_retries
        self.base_delay = base_delay

    def execute(
        self,
        operation: Callable[[], T],
        stats: RetryStats | None = None
    ) -> T:

        if stats is None:
            stats = RetryStats()

        for attempt in range(self.max_retries + 1):

            stats.attempts += 1

            try:

                return operation()

            except TransientModelError:

                if attempt == self.max_retries:
                    raise

                delay = self.base_delay * (2 ** attempt)

                print(f"Attempt {attempt + 1} failed")
                print(f"Retrying in {delay} seconds")

                time.sleep(delay)

                stats.retries += 1

        raise RuntimeError("Unexpected retry state")