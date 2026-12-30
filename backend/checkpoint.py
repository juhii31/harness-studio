import json
import os
import tempfile

from dataclasses import dataclass, field, asdict
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone


@dataclass
class Checkpoint:

    task_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    trace_id: str = ""

    step: int = 0
    status: str = "running"

    messages: list[dict] = field(
        default_factory=list
    )

    attempts: int = 0
    retries: int = 0

    result: str | None = None

    elapsed_ms: float = 0.0

    updated_at: str = field(
        default_factory=lambda:
        datetime.now(timezone.utc).isoformat()
    )


class CheckpointManager:

    def __init__(
        self,
        directory="data/checkpoints"
    ):

        self.directory = Path(directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

    def _get_path(self, task_id: str) -> Path:

        if (
            not task_id
            or not all(
                c.isascii() and (
                    c.isalnum() or c in "-_"
                )
                for c in task_id
            )
        ):
            raise ValueError("Invalid task ID")

        return self.directory / f"{task_id}.json"

    def save(self, checkpoint: Checkpoint):

        path = self._get_path(checkpoint.task_id)

        checkpoint.updated_at = (
            datetime.now(timezone.utc).isoformat()
        )

        temp_path = None

        try:

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.directory,
                suffix=".tmp",
                delete=False
            ) as file:

                temp_path = Path(file.name)

                json.dump(
                    asdict(checkpoint),
                    file,
                    indent=4
                )

                file.flush()
                os.fsync(file.fileno())

            os.replace(temp_path, path)

        finally:

            if temp_path is not None:

                temp_path.unlink(missing_ok=True)

    def load(self, task_id: str) -> Checkpoint:

        path = self._get_path(task_id)

        if not path.exists():

            raise FileNotFoundError(
                f"Checkpoint not found: {task_id}"
            )

        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        checkpoint = Checkpoint(**data)

        if checkpoint.task_id != task_id:

            raise ValueError(
                "Checkpoint ID mismatch"
            )

        return checkpoint

    def exists(self, task_id: str) -> bool:

        return self._get_path(task_id).exists()

    def delete(self, task_id: str):

        self._get_path(task_id).unlink(
            missing_ok=True
        )

    def list_checkpoints(self) -> list[str]:

        return sorted(
            path.stem
            for path in self.directory.glob("*.json")
        )