from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4
import time


class TaskStatus(str, Enum):

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TaskState:

    prompt: str

    task_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    status: TaskStatus = TaskStatus.PENDING

    result: str | None = None
    error: str | None = None

    created_at: float = field(
        default_factory=time.time
    )

    started_at: float | None = None
    completed_at: float | None = None
    execution_time: float | None = None

    attempts: int = 0
    retry_count: int = 0