"""SQLAlchemy async storage and analytics engine for validation failure records."""

import hashlib
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, func, select, update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.pool import NullPool, StaticPool

from structured_agent.logging.redactor import SecretRedactor, default_redactor


class Base(DeclarativeBase):
    """SQLAlchemy Declarative Base for failure store models."""


class ValidationFailureModel(Base):
    """Relational table persisting sanitized model validation failure incidents."""

    __tablename__ = "validation_failures"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(UTC),
        index=True,
    )
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    schema_name: Mapped[str] = mapped_column(String(128), index=True)
    schema_version: Mapped[str] = mapped_column(String(32), default="v1")
    model: Mapped[str] = mapped_column(String(128), index=True)
    attempt_number: Mapped[int] = mapped_column(Integer)
    failure_class: Mapped[str] = mapped_column(String(64))
    field_path: Mapped[str] = mapped_column(String(256), index=True)
    error_type: Mapped[str] = mapped_column(String(64), index=True)
    error_message: Mapped[str] = mapped_column(Text)
    raw_output_snippet: Mapped[str] = mapped_column(Text)
    prompt_hash: Mapped[str] = mapped_column(String(64))
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    tokens_used: Mapped[int] = mapped_column(Integer, default=0)
    eventual_success: Mapped[bool] = mapped_column(Boolean, default=False, index=True)


@dataclass(frozen=True)
class FailureRecordInput:
    """Input payload for recording a validation failure."""

    request_id: str
    schema_name: str
    model: str
    attempt_number: int
    failure_class: str
    field_path: str
    error_type: str
    error_message: str
    raw_output: str
    prompt: str
    schema_version: str = "v1"
    latency_ms: float = 0.0
    tokens_used: int = 0
    timestamp: datetime | None = None


class BaseValidationFailureStore(ABC):
    """Swappable interface for failure persistence (SQLite, PostgreSQL, etc.)."""

    @abstractmethod
    async def initialize(self) -> None:
        """Create tables and indexes."""

    @abstractmethod
    async def record_failure(self, record: FailureRecordInput) -> bool:
        """Sanitize and persist a validation failure record.

        Returns:
            True if persisted, False if dropped due to sampling rate.
        """

    @abstractmethod
    async def mark_eventual_success(self, request_id: str) -> int:
        """Mark all failures with this request_id as having eventually succeeded on retry."""

    @abstractmethod
    async def get_top_failing_fields(
        self,
        since: datetime | None = None,
        schema_name: str | None = None,
        schema_version: str | None = None,
        limit: int = 10,
    ) -> list[tuple[str, int]]:
        """Return the most frequent failing field paths and occurrence counts."""

    @abstractmethod
    async def get_top_error_types(
        self,
        since: datetime | None = None,
        schema_name: str | None = None,
        schema_version: str | None = None,
        limit: int = 10,
    ) -> list[tuple[str, int]]:
        """Return the most frequent error types and occurrence counts."""

    @abstractmethod
    async def get_per_model_failure_rates(
        self,
        since: datetime | None = None,
        schema_name: str | None = None,
    ) -> dict[str, int]:
        """Return total failure counts segmented by model."""

    @abstractmethod
    async def get_retry_success_rate(
        self,
        since: datetime | None = None,
        schema_name: str | None = None,
    ) -> float:
        """Calculate percentage (0.0 to 100.0) of failed requests that eventually recovered."""

    @abstractmethod
    async def close(self) -> None:
        """Release database connections."""


class SQLAlchemyValidationFailureStore(BaseValidationFailureStore):
    """Async SQLAlchemy implementation of the ValidationFailureStore.

    Supports SQLite (aiosqlite) or PostgreSQL (asyncpg).
    Enforces automatic secret redaction, output truncation, and configurable sampling.
    """

    def __init__(
        self,
        db_url: str = "sqlite+aiosqlite:///validation_failures.db",
        *,
        redactor: SecretRedactor | None = None,
        sampling_rate: float = 1.0,
        max_snippet_length: int = 500,
    ) -> None:
        self.db_url = db_url
        self.redactor = redactor or default_redactor
        self.sampling_rate = max(0.0, min(1.0, sampling_rate))
        self.max_snippet_length = max_snippet_length

        engine_kwargs: dict[str, Any] = {"echo": False}
        if self.db_url.startswith("sqlite+aiosqlite"):
            if ":memory:" in self.db_url:
                engine_kwargs["poolclass"] = StaticPool
            else:
                engine_kwargs["poolclass"] = NullPool

        self.engine: AsyncEngine = create_async_engine(self.db_url, **engine_kwargs)
        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self.engine,
            expire_on_commit=False,
        )

    async def initialize(self) -> None:
        """Create database tables and schema if not present."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def record_failure(self, record: FailureRecordInput) -> bool:
        """Sanitize and record a failure incident."""
        # 1. Apply sampling rate
        if self.sampling_rate < 1.0 and random.random() > self.sampling_rate:
            return False

        # 2. Sanitize and truncate raw output & error message
        sanitized_snippet = self.redactor.redact_and_truncate(
            record.raw_output, max_length=self.max_snippet_length
        )
        sanitized_message = self.redactor.redact_text(record.error_message)

        # 3. Compute prompt hash for correlation without storing full prompt
        prompt_hash = hashlib.sha256(record.prompt.encode("utf-8")).hexdigest()[:16]

        ts = record.timestamp or datetime.now(UTC)

        db_model = ValidationFailureModel(
            timestamp=ts,
            request_id=record.request_id,
            schema_name=record.schema_name,
            schema_version=record.schema_version,
            model=record.model,
            attempt_number=record.attempt_number,
            failure_class=record.failure_class,
            field_path=record.field_path,
            error_type=record.error_type,
            error_message=sanitized_message,
            raw_output_snippet=sanitized_snippet,
            prompt_hash=prompt_hash,
            latency_ms=record.latency_ms,
            tokens_used=record.tokens_used,
            eventual_success=False,
        )

        async with self.session_factory() as session, session.begin():
            session.add(db_model)

        return True

    async def mark_eventual_success(self, request_id: str) -> int:
        """Flag all failures for the given request_id as eventually succeeded."""
        async with self.session_factory() as session, session.begin():
            stmt = (
                update(ValidationFailureModel)
                .where(ValidationFailureModel.request_id == request_id)
                .values(eventual_success=True)
            )
            result = await session.execute(stmt)
            return int(result.rowcount)  # type: ignore[attr-defined]

    def _apply_filters(
        self,
        query: Any,
        since: datetime | None,
        schema_name: str | None,
        schema_version: str | None = None,
    ) -> Any:
        """Helper to apply standard time and schema filters."""
        if since is not None:
            query = query.where(ValidationFailureModel.timestamp >= since)
        if schema_name is not None:
            query = query.where(ValidationFailureModel.schema_name == schema_name)
        if schema_version is not None:
            query = query.where(ValidationFailureModel.schema_version == schema_version)
        return query

    async def get_top_failing_fields(
        self,
        since: datetime | None = None,
        schema_name: str | None = None,
        schema_version: str | None = None,
        limit: int = 10,
    ) -> list[tuple[str, int]]:
        """Query most frequent failing fields."""
        async with self.session_factory() as session:
            stmt = select(
                ValidationFailureModel.field_path,
                func.count(ValidationFailureModel.id).label("fail_count"),
            ).group_by(ValidationFailureModel.field_path)

            stmt = self._apply_filters(stmt, since, schema_name, schema_version)
            stmt = stmt.order_by(func.count(ValidationFailureModel.id).desc()).limit(limit)

            rows = await session.execute(stmt)
            return [(str(row[0]), int(row[1])) for row in rows.all()]

    async def get_top_error_types(
        self,
        since: datetime | None = None,
        schema_name: str | None = None,
        schema_version: str | None = None,
        limit: int = 10,
    ) -> list[tuple[str, int]]:
        """Query most frequent error types."""
        async with self.session_factory() as session:
            stmt = select(
                ValidationFailureModel.error_type,
                func.count(ValidationFailureModel.id).label("fail_count"),
            ).group_by(ValidationFailureModel.error_type)

            stmt = self._apply_filters(stmt, since, schema_name, schema_version)
            stmt = stmt.order_by(func.count(ValidationFailureModel.id).desc()).limit(limit)

            rows = await session.execute(stmt)
            return [(str(row[0]), int(row[1])) for row in rows.all()]

    async def get_per_model_failure_rates(
        self,
        since: datetime | None = None,
        schema_name: str | None = None,
    ) -> dict[str, int]:
        """Query total failures per model."""
        async with self.session_factory() as session:
            stmt = select(
                ValidationFailureModel.model,
                func.count(ValidationFailureModel.id).label("fail_count"),
            ).group_by(ValidationFailureModel.model)

            stmt = self._apply_filters(stmt, since, schema_name)
            stmt = stmt.order_by(func.count(ValidationFailureModel.id).desc())

            rows = await session.execute(stmt)
            return {str(row[0]): int(row[1]) for row in rows.all()}

    async def get_retry_success_rate(
        self,
        since: datetime | None = None,
        schema_name: str | None = None,
    ) -> float:
        """Calculate the proportion of failed requests that later recovered."""
        async with self.session_factory() as session:
            # Total unique requests with failures
            total_reqs_stmt = select(
                func.count(func.distinct(ValidationFailureModel.request_id))
            )
            total_reqs_stmt = self._apply_filters(total_reqs_stmt, since, schema_name)
            total_res = await session.execute(total_reqs_stmt)
            total_failed_reqs = total_res.scalar_one_or_none() or 0

            if total_failed_reqs == 0:
                return 0.0

            # Unique requests that were marked eventual_success = True
            rec_stmt = select(
                func.count(func.distinct(ValidationFailureModel.request_id))
            ).where(ValidationFailureModel.eventual_success.is_(True))
            rec_stmt = self._apply_filters(rec_stmt, since, schema_name)
            rec_res = await session.execute(rec_stmt)
            recovered_reqs = rec_res.scalar_one_or_none() or 0

            return round((recovered_reqs / total_failed_reqs) * 100.0, 2)

    async def close(self) -> None:
        """Dispose of the connection pool."""
        await self.engine.dispose()
