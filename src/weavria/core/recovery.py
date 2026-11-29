"""Explicit current-run context recovery, never a tool authorization or execution fact."""

import hashlib
from typing import Literal, Self

from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from ._schema import ContractModel, NonBlankString


class RecoveryLimits(BaseModel):
    """Run-wide control-round and original-value payload quotas."""

    model_config = ContractModel.model_config
    schema_version: Literal[1, 2, 3, 4] = 1
    retention: Literal["latest", "chain"] = "latest"
    # v3 固定查询候选的边界, 使重开运行时能重建相同索引。
    query_unit: Literal["passage", "line"] = "passage"
    # v4 允许在决策请求中标明最后一次取证和最后一次提交的机会。
    delivery_budget_guidance: bool = False

    @field_validator("schema_version", mode="before")
    @classmethod
    def version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)

    @model_serializer(mode="wrap")
    def preserve_legacy_wire(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data = handler(self)
        if self.schema_version == 1:
            data.pop("retention", None)
        if self.schema_version < 3:
            data.pop("query_unit", None)
        if self.schema_version < 4:
            data.pop("delivery_budget_guidance", None)
        return data

    @model_validator(mode="after")
    def versioned_policy(self) -> Self:
        if self.schema_version == 1 and self.retention != "latest":
            raise ValueError("chain retention requires recovery limits v2")
        if self.schema_version < 3 and self.query_unit != "passage":
            raise ValueError("line query units require recovery limits v3")
        if self.schema_version < 4 and self.delivery_budget_guidance:
            raise ValueError("delivery budget guidance requires recovery limits v4")
        return self

    max_rounds: int = Field(default=4, ge=1, le=32)
    max_ranges: int = Field(default=4, ge=1, le=8)
    max_bytes_per_round: int = Field(default=4096, ge=32, le=32768)
    max_total_bytes: int = Field(default=16384, ge=32, le=262144)


class RecoverContext(ContractModel):
    """Search accepted current-run sources, or request an exact source field range."""

    kind: Literal["recover_context"] = "recover_context"
    query: str | None = Field(default=None, min_length=1, max_length=2048)
    call_id: NonBlankString | None = None
    source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    pointer: str = Field(default="", pattern=r"^(?:|/(?:[^~]|~[01])*)$", max_length=1024)
    start: int = Field(default=0, ge=0)
    length: int = Field(default=1000, ge=1, le=4000)

    @model_validator(mode="after")
    def validate_target(self) -> Self:
        if (self.call_id is None) != (self.source_sha256 is None):
            raise ValueError("exact recovery requires call identity and source digest")
        if (self.query is None) == (self.call_id is None):
            raise ValueError("recovery requires exactly one query or exact source")
        if self.query is not None and (
            not self.query.strip() or self.pointer or self.start or self.length != 1000
        ):
            raise ValueError("search recovery does not accept source range arguments")
        if len(self.model_dump_json().encode()) > 8192:
            raise ValueError("recovery request exceeds its encoded limit")
        return self


class RecoveryRange(ContractModel):
    """Address of an exact original value; bodies remain in the immutable artifact store."""

    call_id: NonBlankString
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    pointer: str = Field(pattern=r"^(?:|/(?:[^~]|~[01])*)$")
    kind: Literal["text", "value"]
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    value_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    value_bytes: int = Field(gt=0, le=32768)

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if (self.kind == "text" and self.end <= self.start) or (
            self.kind == "value" and (self.start or self.end)
        ):
            raise ValueError("recovery range extent contradicts its value kind")
        return self


type RecoveryStatus = Literal[
    "recovered", "no_match", "redundant", "invalid_source", "budget", "limit", "stale"
]


class RecoveryNotice(ContractModel):
    kind: Literal["context_recovery"] = "context_recovery"
    request_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    status: RecoveryStatus
    round: int = Field(ge=1)
    remaining_rounds: int = Field(ge=0)
    ranges: int = Field(ge=0, le=8)
    recovered_bytes: int = Field(ge=0)


class RecoveryResolved(ContractModel):
    kind: Literal["context_recovery_resolved"] = "context_recovery_resolved"
    task_revision: int = Field(ge=1)
    corpus_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    notice: RecoveryNotice
    ranges: tuple[RecoveryRange, ...] = Field(default=(), max_length=8)

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if (self.notice.status == "recovered") != bool(self.ranges):
            raise ValueError("only successful recovery carries ranges")
        if self.notice.ranges != len(self.ranges) or self.notice.recovered_bytes != sum(
            part.value_bytes for part in self.ranges
        ):
            raise ValueError("recovery accounting differs from selected ranges")
        return self


def recovery_digest(ranges: tuple[RecoveryRange, ...]) -> str:
    """Stable binding for a complete ordered recovery selection."""
    return hashlib.sha256(
        ("[" + ",".join(r.model_dump_json() for r in ranges) + "]").encode()
    ).hexdigest()
