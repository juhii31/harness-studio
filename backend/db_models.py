from datetime import datetime, timezone

from sqlalchemy import (
    String,
    Text,
    Float,
    DateTime,
    CheckConstraint
)

from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from backend.database import Base


def utc_now():
    return datetime.now(timezone.utc)


class TaskModel(Base):

    __tablename__ = "tasks"

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', "
            "'completed', 'failed')",
            name="valid_task_status"
        ),
    )

    task_id: Mapped[str] = mapped_column(
        String(36), primary_key=True
    )

    prompt: Mapped[str] = mapped_column(
        Text, nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(20),
        default="pending",
        index=True,
        nullable=False
    )

    task_type: Mapped[str] = mapped_column(
        String(30), nullable=False
    )

    model_name: Mapped[str] = mapped_column(
        String(100), nullable=False
    )

    predictor_model_name: Mapped[str] = mapped_column(
        String(100), nullable=False
    )

    predictor_model_version: Mapped[str] = mapped_column(
        String(100), nullable=False
    )

    predicted_execution_time_ms: Mapped[float] = mapped_column(
        Float, nullable=False
    )

    actual_execution_time_ms: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )

    prediction_error_ms: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )

    result: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )

    error: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )

    trace: Mapped[list] = mapped_column(
        JSONB, default=list, nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )