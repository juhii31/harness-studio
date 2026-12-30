import json
import time

from uuid import uuid4
from pathlib import Path
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any


@dataclass
class TraceEvent:

    trace_id: str
    event: str

    event_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    timestamp: str = field(
        default_factory=lambda:
        datetime.now(timezone.utc).isoformat()
    )

    step: int | None = None
    duration_ms: float | None = None
    status: str = "success"

    metadata: dict[str, Any] = field(
        default_factory=dict
    )


class ExecutionTracer:

    def __init__(self):

        self.trace_id = str(uuid4())
        self.events: list[TraceEvent] = []
        self.start_time = time.perf_counter()

    def record(
        self,
        event: str,
        step: int | None = None,
        duration_ms: float | None = None,
        status: str = "success",
        **metadata
    ) -> TraceEvent:

        trace_event = TraceEvent(
            trace_id=self.trace_id,
            event=event,
            step=step,
            duration_ms=duration_ms,
            status=status,
            metadata=metadata
        )

        self.events.append(trace_event)

        return trace_event

    def elapsed_ms(self) -> float:

        return (
            time.perf_counter() - self.start_time
        ) * 1000

    def to_dict(self) -> list[dict]:

        return [
            asdict(event)
            for event in self.events
        ]

    def save(
        self,
        path: str = "data/traces.jsonl"
    ) -> None:

        file_path = Path(path)

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with file_path.open(
            "a",
            encoding="utf-8"
        ) as file:

            for event in self.to_dict():

                file.write(
                    json.dumps(event) + "\n"
                )