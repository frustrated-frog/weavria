"""Provider-independent model input, structured history and normalized output."""

from typing import Literal, Self

from pydantic import BaseModel, Field, JsonValue, TypeAdapter, field_validator, model_validator

from ._schema import ContractModel, NonBlankString
from .actions import AgentAction, ToolCallAction
from .messages import Message, MessageRole
from .outcomes import Observation


def can_offer_json_fields(fields: tuple[str, ...]) -> bool:
    """检查直接交付字段的协议歧义与编码开销。"""
    # 有动作协议同名键的业务对象仍可在 Finish.output 里表达。限制真实 UTF-8/转义
    # 字节数,为已有控制通道中的原候选摘要、错误码及纠错文本留足空间。
    return (
        bool(fields)
        and len(fields) == len(set(fields))
        and all(name.strip() for name in fields)
        and not {
            "decision",
            "action",
            "schema_version",
            "kind",
            "reuse_arguments_from_call_id",
        }.intersection(fields)
        and len(TypeAdapter(tuple[str, ...]).dump_json(fields)) <= 160
    )


class TaskInput(BaseModel):
    """Current goal and constraints, supplied by the host rather than inferred."""

    model_config = ContractModel.model_config
    schema_version: Literal[1, 2] = 1
    goal: NonBlankString
    constraints: tuple[NonBlankString, ...] = ()
    revision: int = Field(default=1, ge=1)

    # v2 的字段来自宿主本次输入。将其放在任务内,使 Journal 和投影摘要自然绑定本修订。
    json_object_fields: tuple[str, ...] = Field(default=(), exclude_if=lambda fields: not fields)

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)

    @field_validator("json_object_fields")
    @classmethod
    def canonical_fields(cls, fields: tuple[str, ...]) -> tuple[str, ...]:
        # 字段顺序不改变可提交的对象,也不应改变重复输入的身份或任务摘要。
        return tuple(sorted(fields))

    @model_validator(mode="after")
    def validate_output_fields(self) -> Self:
        if self.schema_version == 2:
            if not can_offer_json_fields(self.json_object_fields) or (
                "read_assessment" in self.json_object_fields
            ):
                raise ValueError("direct JSON finish needs bounded, unambiguous field names")
        elif self.json_object_fields:
            raise ValueError("direct JSON finish requires TaskInput v2")
        return self


class ApplicationObservation(ContractModel):
    """Bounded navigation/UI context that is not authoritative task evidence."""

    kind: Literal["application_context"] = "application_context"
    observation_id: NonBlankString
    input_id: NonBlankString
    provider: NonBlankString
    payload_schema: NonBlankString
    trust: Literal["navigation_context"] = "navigation_context"
    payload: dict[str, JsonValue]

    @model_validator(mode="after")
    def validate_size(self) -> Self:
        if len(self.model_dump_json().encode()) > 16_384:
            raise ValueError("application observation exceeds 16384 encoded bytes")
        return self


class TaskObservation(BaseModel):
    """A bounded, low-trust semantic projection tied to one accepted user input.

    The payload can guide a model but cannot replace ``TaskInput`` or authorize an
    effect. Its producer and schema remain explicit so Runtime traces never confuse
    model interpretation with host-owned requirements.
    """

    model_config = ContractModel.model_config
    schema_version: Literal[1, 2] = 1

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)

    kind: Literal["task_understanding"] = "task_understanding"
    observation_id: NonBlankString
    input_id: NonBlankString
    task_revision: int = Field(ge=1)
    frame_revision: int = Field(ge=1)
    producer_version: NonBlankString
    payload_schema: Literal[
        "weavria.task-frame/1",
        "weavria.task-frame/2",
        "weavria.task-frame/3",
        "weavria.task-frame/4",
        "weavria.task-frame/5",
        "weavria.task-frame/6",
    ] = "weavria.task-frame/1"
    trust: Literal["model_inference"] = "model_inference"
    payload: dict[str, JsonValue]

    @model_validator(mode="after")
    def validate_size(self) -> Self:
        limit = 16_384 if self.schema_version == 1 else 65_536
        if len(self.model_dump_json().encode()) > limit:
            raise ValueError(f"task observation exceeds {limit} encoded bytes")
        return self


def validate_task_observation(task: TaskInput, observation: TaskObservation | None) -> None:
    if observation is not None and observation.task_revision != task.revision:
        raise ValueError("task observation must belong to the current task revision")


class ToolExchange(ContractModel):
    """One completed call and its observation, inseparable during selection."""

    kind: Literal["tool_exchange"] = "tool_exchange"
    action: ToolCallAction
    observation: Observation

    @model_validator(mode="after")
    def validate_correlation(self) -> Self:
        """An observation must belong to the same call and tool."""
        if self.action.call_id != self.observation.call_id:
            raise ValueError("tool exchange call IDs must match")
        if self.action.tool_name != self.observation.tool_name:
            raise ValueError("tool exchange names must match")
        return self


type HistoryEntry = Message | ToolExchange


def validate_history(history: tuple[HistoryEntry, ...]) -> None:
    """Shared pairing and role checks for both supported request protocols."""
    seen: set[str] = set()
    for entry in history:
        if isinstance(entry, Message):
            if entry.role not in (MessageRole.USER, MessageRole.ASSISTANT):
                raise ValueError("history accepts only user/assistant text or tool exchanges")
        else:
            if entry.action.call_id in seen:
                raise ValueError("history tool call IDs must be unique")
            seen.add(entry.action.call_id)


class ModelRequest(ContractModel):
    """Host instructions, current task and selected chronological history."""

    instructions: str
    task: TaskInput
    task_observation: TaskObservation | None = None
    history: tuple[HistoryEntry, ...] = ()

    @model_validator(mode="after")
    def validate_history(self) -> Self:
        """Reject role injection, orphan tool text and duplicate call identities."""
        validate_history(self.history)
        validate_task_observation(self.task, self.task_observation)
        return self


class ModelResponse(ContractModel):
    """Exactly one normalized action; validation does not authorize execution."""

    action: AgentAction
