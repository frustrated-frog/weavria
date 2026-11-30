"""v3 execution control: explicit admission and candidate-completion decisions."""

import hashlib
import json
from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    field_validator,
    model_serializer,
    model_validator,
)

from ._schema import ContractModel, NonBlankString
from .actions import FinishAction, ToolCallAction
from .delivery import EvidenceAccessProof, EvidenceNavigationProof
from .errors import ErrorCategory, ModelOutputDiagnostic, RunError
from .evidence_access import EvidenceAccessView
from .execution import (
    ContextSelected,
    DecisionDiscarded,
    ExecutionEvent,
    FeedbackDelivery,
    ModelStarted,
    RunEnded,
    RunStarted,
    TaskRevised,
    ToolRecorded,
    ToolStarted,
)
from .intervention import ActionValueContext, InterventionDecision
from .lifecycle import RunStatus
from .model_io import (
    HistoryEntry,
    TaskInput,
    TaskObservation,
    can_offer_json_fields,
    validate_task_observation,
)
from .outcomes import AgentResult
from .progress import ProgressAssessment
from .read_retry import ReadRetryPrediction
from .recovery import RecoveryNotice, RecoveryResolved
from .task_view import TaskModelView
from .turns import (
    CallSkipped,
    ModelTurn,
    ToolBatch,
    TurnDecided,
    TurnFeedback,
    TurnSettled,
    validate_turn_feedback,
)

CONTROL_FEEDBACK_BYTES = 1024
COMPLETION_GUIDANCE_JSON_BYTES = 258


def fit_completion_guidance(value: str) -> str:
    """Fit trusted repair guidance to the exact serialized protocol budget."""
    adapter = TypeAdapter(str)
    if len(adapter.dump_json(value)) <= COMPLETION_GUIDANCE_JSON_BYTES:
        return value
    suffix = "…"
    low, high = 0, len(value)
    accepted = suffix
    while low <= high:
        middle = (low + high) // 2
        candidate = value[:middle].rstrip() + suffix
        if len(adapter.dump_json(candidate)) <= COMPLETION_GUIDANCE_JSON_BYTES:
            accepted = candidate
            low = middle + 1
        else:
            high = middle - 1
    return accepted


class FeedbackBounds(ContractModel):
    """Enforced receipt bounds used to prove a serialized minimum-feedback ceiling."""

    max_artifact_id_json_bytes: int = Field(default=130, ge=3, le=4096)
    max_result_bytes: int = Field(default=4_000_000, ge=1, le=1_000_000_000)


class FeedbackEnvelopeBound(ContractModel):
    """An admitted, action-bound ceiling for one next-turn tool exchange."""

    call_id: NonBlankString
    tool_name: NonBlankString
    tool_version: NonBlankString
    delivery: FeedbackDelivery
    estimator_version: NonBlankString
    action_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    max_exchange_bytes: int = Field(gt=0)


class ArtifactPageRetry(ContractModel):
    """Original source cursor for a rejected read, excluding untrusted result content."""

    artifact_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    pointer: str = Field(max_length=128)
    start: int = Field(ge=0, le=2**63 - 1)


class ReplanNeed(ContractModel):
    """A bounded gap selected from the current committed need ledger."""

    need_id: str = Field(min_length=1, max_length=128)
    missing_fields: tuple[Annotated[str, Field(min_length=1, max_length=96)], ...] = Field(
        default=(), max_length=3
    )


class ReplanPrior(ContractModel):
    """A reference to an accepted outcome, without copying its payload."""

    call_id: str = Field(min_length=1, max_length=128)
    source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    failure_category: ErrorCategory | None = None

    @model_validator(mode="after")
    def require_one_outcome(self) -> Self:
        if (self.source_sha256 is None) == (self.failure_category is None):
            raise ValueError("replan reference requires exactly one accepted outcome")
        return self


class ToolReplan(ContractModel):
    call_index: int = Field(ge=0, le=31)
    tool_name: str | None = Field(default=None, min_length=1, max_length=64)
    duplicate_of_index: int | None = Field(default=None, ge=0, le=31)
    prior: ReplanPrior | None = None
    open_needs: tuple[ReplanNeed, ...] = Field(default=(), max_length=3)

    @model_validator(mode="after")
    def bind_duplicate(self) -> Self:
        if self.duplicate_of_index is not None and (
            self.duplicate_of_index >= self.call_index or self.prior is not None
        ):
            raise ValueError("an in-batch duplicate must point to an earlier proposal")
        return self


class AdmissionNotice(BaseModel):
    model_config = ContractModel.model_config

    @field_validator("schema_version", mode="before")
    @classmethod
    def version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)

    schema_version: Literal[1, 2, 3, 4, 5, 6, 7, 8] = 1
    # 建议只针对原提案中指定的一次调用单独重提,0 表示最低页也无法容纳。
    page_call_index: int | None = Field(default=None, ge=0, le=31)
    page_parameter: str | None = Field(default=None, min_length=1, max_length=64)
    page_maximum: int | None = Field(default=None, ge=0)

    artifact_page_retry: ArtifactPageRetry | None = None
    unavailable_calls: tuple[
        tuple[int, Annotated[str, Field(min_length=1, max_length=64)] | None], ...
    ] = Field(default=(), max_length=32)
    capability_epoch_changed: bool | None = None
    replan: ToolReplan | None = None
    retry_read: ToolCallAction | None = None
    # 完整可复制的模型选择。原参数仍在被拒的事件中,控制通道只携带引用。
    return_to_retry_alone: ModelTurn | None = None

    @model_serializer(mode="wrap")
    def preserve_legacy_wire(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data = handler(self)
        if self.schema_version != 8:
            data.pop("return_to_retry_alone", None)
        if self.schema_version != 7:
            data.pop("retry_read", None)
        if self.schema_version in {1, 5, 6, 7}:
            for key in ("page_call_index", "page_parameter", "page_maximum"):
                data.pop(key, None)
        if self.schema_version not in {3, 8}:
            data.pop("artifact_page_retry", None)
        if self.schema_version not in {4, 5}:
            data.pop("unavailable_calls", None)
        if self.schema_version != 5:
            data.pop("capability_epoch_changed", None)
        if self.schema_version != 6:
            data.pop("replan", None)
        return data

    kind: Literal["admission_rejected"] = "admission_rejected"
    reason: Literal["feedback_budget", "tool_budget", "capability_view", "no_progress"]
    proposal_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    proposed_calls: int = Field(ge=1, le=32)
    required_bytes: int = Field(ge=0)
    budget_bytes: int = Field(gt=0)
    remaining_tool_calls: int = Field(ge=0)
    recommended_max_calls: int | None = Field(default=None, ge=0, le=32)
    progress_fingerprint_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    canonical_tool_key_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    progress_reason: Literal["repeated_action", "stagnant_action_family"] | None = None
    action_family_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    prior_family_attempts: int | None = Field(default=None, ge=0)

    def offers_turn(self, turn: ModelTurn) -> bool:
        """模型可自行分配新的调用 ID,所选工具和旧参数身份必须与当前通知一致。"""
        offered = self.return_to_retry_alone
        return (
            offered is not None
            and isinstance(offered.decision, ToolBatch)
            and isinstance(turn.decision, ToolBatch)
            and turn.reuse_arguments_from_call_id == offered.reuse_arguments_from_call_id
            and turn.decision.calls[0].tool_name == offered.decision.calls[0].tool_name
        )

    @model_validator(mode="after")
    def bound_notice(self) -> Self:
        if (self.schema_version == 8) != (self.return_to_retry_alone is not None):
            raise ValueError("a referenced singleton requires notice v8")
        if self.return_to_retry_alone is not None and not (
            self.reason == "feedback_budget"
            and self.proposed_calls >= 2
            and self.recommended_max_calls == 1
            and self.remaining_tool_calls > 0
            and self.return_to_retry_alone.schema_version == 3
        ):
            raise ValueError("referenced singleton must bind one feasible mixed-batch alternative")
        if self.schema_version == 7:
            if self.reason != "feedback_budget" or self.recommended_max_calls != int(
                self.retry_read is not None
            ):
                raise ValueError(
                    "checked read advice must bind an offered singleton or report none"
                )
        elif self.retry_read is not None:
            raise ValueError("checked read requires notice v7")
        if (self.schema_version == 5) != (self.capability_epoch_changed is not None):
            raise ValueError("v5 must declare whether the capability epoch changed")
        if self.schema_version == 4 and any(name is None for _, name in self.unavailable_calls):
            raise ValueError("v4 capability diagnostics require tool names")
        if (
            self.schema_version == 5
            and not self.capability_epoch_changed
            and not self.unavailable_calls
        ):
            raise ValueError("capability rejection needs unavailable calls or an epoch change")
        if self.schema_version in {4, 5}:
            indices = tuple(index for index, _ in self.unavailable_calls)
            if self.reason != "capability_view" or indices != tuple(
                sorted({index for index in indices if 0 <= index < self.proposed_calls})
            ):
                raise ValueError("capability rejection requires ordered proposal indices")
        elif self.unavailable_calls:
            raise ValueError("unavailable calls require a capability rejection")
        if (self.schema_version == 6) != (self.replan is not None):
            raise ValueError("replan feedback requires a v6 notice")
        if self.replan is not None and (
            self.reason != "no_progress"
            or self.progress_reason is None
            or self.replan.call_index >= self.proposed_calls
            or (
                self.replan.duplicate_of_index is not None
                and self.progress_reason != "repeated_action"
            )
        ):
            raise ValueError("replan feedback must bind a rejected no-progress call")
        advice = (self.page_call_index, self.page_parameter, self.page_maximum)
        if any(x is not None for x in advice):
            if (
                self.schema_version not in {2, 3, 8}
                or self.reason != "feedback_budget"
                or any(x is None for x in advice)
            ):
                raise ValueError("page advice requires a complete feedback-budget notice")
            if self.page_call_index is not None and self.page_call_index >= self.proposed_calls:
                raise ValueError("page advice must reference a proposed call")
        if (
            (self.schema_version == 3 and self.artifact_page_retry is None)
            or (self.schema_version not in {3, 8} and self.artifact_page_retry is not None)
            or (
                self.artifact_page_retry is not None
                and (self.page_parameter != "length" or not self.page_maximum)
            )
        ):
            raise ValueError("an artifact retry cursor requires feasible v3 length advice")
        progress = self.reason == "no_progress"
        if progress != (
            self.progress_fingerprint_sha256 is not None
            and self.canonical_tool_key_sha256 is not None
        ):
            raise ValueError("no-progress rejection requires both diagnostic digests")
        progress_details = (
            self.progress_reason,
            self.action_family_sha256,
            self.prior_family_attempts,
        )
        # Detail fields were added compatibly to v3. Old persisted notices may omit all three;
        # newly emitted notices either provide the complete diagnostic tuple or none of it.
        if any(item is not None for item in progress_details) and not all(
            item is not None for item in progress_details
        ):
            raise ValueError("no-progress detail fields must be complete")
        if not progress and any(item is not None for item in progress_details):
            raise ValueError("only no-progress rejection can carry progress details")
        if self.recommended_max_calls is not None and self.reason not in {
            "feedback_budget",
            "tool_budget",
        }:
            raise ValueError("only budget rejection can recommend a smaller next batch")
        if (
            self.reason == "feedback_budget"
            and self.recommended_max_calls is not None
            and self.recommended_max_calls > self.proposed_calls
        ):
            raise ValueError("feedback recommendation cannot expand the rejected batch")
        if (
            self.reason == "tool_budget"
            and self.recommended_max_calls is not None
            and self.recommended_max_calls > self.remaining_tool_calls
        ):
            raise ValueError("tool-budget recommendation exceeds remaining calls")
        if len(self.model_dump_json().encode()) > CONTROL_FEEDBACK_BYTES:
            raise ValueError("admission notice exceeds its reserved channel")
        return self


class CompletionRepair(BaseModel):
    model_config = ContractModel.model_config
    schema_version: Literal[1, 2, 3] = 1
    kind: Literal["repair"] = "repair"
    issue_codes: tuple[Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")], ...] = Field(
        min_length=1, max_length=8
    )
    guidance: NonBlankString

    json_object_fields: tuple[str, ...] = Field(default=(), exclude_if=lambda fields: not fields)

    reusable_call_ids: tuple[Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]{1,80}$")], ...] = Field(
        default=(), max_length=3, exclude_if=lambda ids: not ids
    )

    @field_validator("schema_version", mode="before")
    @classmethod
    def version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)

    @model_validator(mode="after")
    def validate_object_offer(self) -> Self:
        if (self.schema_version == 3) != bool(self.reusable_call_ids) or len(
            set(self.reusable_call_ids)
        ) != len(self.reusable_call_ids):
            raise ValueError("reusable evidence requires unique call IDs and repair v3")
        if self.schema_version == 2:
            if not can_offer_json_fields(self.json_object_fields):
                raise ValueError("direct JSON repair needs bounded, unambiguous field names")
        elif self.json_object_fields:
            raise ValueError("direct JSON repair requires v2")
        return self

    @classmethod
    def for_json_object(
        cls, fields: tuple[str, ...], *, issue_codes: tuple[str, ...], guidance: str
    ) -> Self:
        """由声明输出契约的宿主签发格式选项。过大的字段集合沿用标准 Finish 协议。"""
        if can_offer_json_fields(fields):
            return cls(
                schema_version=2,
                issue_codes=issue_codes,
                guidance=guidance,
                json_object_fields=fields,
            )
        return cls(issue_codes=issue_codes, guidance=guidance)

    @field_validator("guidance")
    @classmethod
    def bound_guidance(cls, value: str) -> str:
        if len(TypeAdapter(str).dump_json(value)) > COMPLETION_GUIDANCE_JSON_BYTES:
            raise ValueError(
                f"completion guidance exceeds {COMPLETION_GUIDANCE_JSON_BYTES} encoded bytes"
            )
        return value


class CompletionAccept(ContractModel):
    kind: Literal["accept"] = "accept"
    outcome: Literal["verified", "unverified"]


class CompletionUnverifiable(ContractModel):
    kind: Literal["unverifiable"] = "unverifiable"
    reason: NonBlankString


type CompletionDecision = Annotated[
    CompletionAccept | CompletionRepair | CompletionUnverifiable, Field(discriminator="kind")
]


class CompletionNotice(ContractModel):
    kind: Literal["completion_repair"] = "completion_repair"
    candidate_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    decision: CompletionRepair


class ProgressNotice(ContractModel):
    """Bounded model-visible projection of a full persisted ProgressAssessment."""

    kind: Literal["progress_notice"] = "progress_notice"
    assessment_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    quality: Literal["positive", "neutral", "regressed", "mixed"]
    feasibility: Literal["ready", "viable", "constrained", "blocked"]
    recommended_action: Literal["verify", "continue", "repair", "replan", "stop"]
    reason_codes: tuple[Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")], ...] = Field(
        min_length=1, max_length=8
    )
    open_obligations: int = Field(ge=0)
    coverage_delta: int
    independent_source_delta: int = Field(ge=0)
    proposed_calls: int = Field(ge=1, le=32)

    @model_validator(mode="after")
    def bound_notice(self) -> Self:
        if len(self.model_dump_json().encode()) > CONTROL_FEEDBACK_BYTES:
            raise ValueError("progress notice exceeds its reserved channel")
        return self

    @classmethod
    def from_assessment(cls, assessment: ProgressAssessment) -> Self:
        return cls(
            assessment_sha256=hashlib.sha256(assessment.model_dump_json().encode()).hexdigest(),
            quality=assessment.quality,
            feasibility=assessment.continuation.feasibility,
            recommended_action=assessment.continuation.recommended_action,
            reason_codes=assessment.continuation.reason_codes,
            open_obligations=assessment.obligations.open_after,
            coverage_delta=assessment.coverage.delta,
            independent_source_delta=len(assessment.information_gain.new_source_sha256s),
            proposed_calls=assessment.cost.proposed_calls,
        )


class ModelOutputRepairNotice(ContractModel):
    """Bounded host feedback after one rejected supplier response."""

    kind: Literal["model_output_repair"] = "model_output_repair"
    failure_ordinal: int = Field(ge=1)
    diagnostic: ModelOutputDiagnostic
    required_action: Literal["return_concise_valid_json"] = "return_concise_valid_json"

    @model_validator(mode="after")
    def bound_notice(self) -> Self:
        if len(self.model_dump_json().encode()) > CONTROL_FEEDBACK_BYTES:
            raise ValueError("model-output repair notice exceeds its reserved channel")
        return self


class InterventionNotice(BaseModel):
    """Bounded explanation emitted only when the exact proposal must be replaced."""

    model_config = ContractModel.model_config
    schema_version: Literal[1, 2] = 1

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)

    kind: Literal["action_reconsideration"] = "action_reconsideration"
    policy_version: NonBlankString
    proposal_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    progress_assessment_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    trigger: Literal[
        "completion_recommended",
        "continuation_blocked",
        "action_value_low_yield",
        "action_value_regression_risk",
    ]
    reason_codes: tuple[Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")], ...] = Field(
        min_length=1, max_length=8
    )
    reconsideration_ordinal: int = Field(ge=1)
    action_value_key_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    action_value_observations: int | None = Field(default=None, ge=0)
    expected_progress_per_call: float | None = Field(default=None, ge=0.0)
    pessimistic_regression_probability: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def bound_notice(self) -> Self:
        if self.schema_version == 1 and (
            self.expected_progress_per_call is not None and self.expected_progress_per_call > 1
        ):
            raise ValueError("legacy notice requires a probability-per-call estimate")
        if len(self.reason_codes) != len(set(self.reason_codes)):
            raise ValueError("intervention reason codes must be unique")
        value_trigger = self.trigger.startswith("action_value_")
        value_details = (
            self.action_value_key_sha256,
            self.action_value_observations,
            self.expected_progress_per_call,
            self.pessimistic_regression_probability,
        )
        if value_trigger != all(item is not None for item in value_details):
            raise ValueError("action-value reconsideration requires its complete estimate")
        if not value_trigger and any(item is not None for item in value_details):
            raise ValueError("non-value reconsideration cannot carry an action-value estimate")
        if len(self.model_dump_json().encode()) > CONTROL_FEEDBACK_BYTES:
            raise ValueError("intervention notice exceeds its reserved channel")
        return self


type ControlFeedback = Annotated[
    AdmissionNotice
    | CompletionNotice
    | ProgressNotice
    | ModelOutputRepairNotice
    | InterventionNotice
    | RecoveryNotice,
    Field(discriminator="kind"),
]


class ControlRequest(BaseModel):
    """v3 observations include auditable rejection and correction, without role elevation."""

    model_config = ContractModel.model_config
    schema_version: Literal[3, 4, 5] = 3
    instructions: str
    task: TaskInput
    task_observation: TaskObservation | None = None
    task_model_view: TaskModelView | None = None
    allow_context_recovery: bool = False
    history: tuple[HistoryEntry, ...] = ()
    feedback: TurnFeedback | None = None
    control: ControlFeedback | None = None

    @property
    def recovery_enabled(self) -> bool:
        return self.schema_version == 4 or (
            self.schema_version == 5 and self.allow_context_recovery
        )

    @model_serializer(mode="wrap")
    def preserve_legacy_request(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # 旧请求不能因为新增了两个空字段就改变字节与摘要。只有 v5 发送新表示,
        # 并通过下方校验保证完整观察和模型视图不会同时进入一次请求。
        data = handler(self)
        if self.schema_version < 5:
            data.pop("task_model_view", None)
            data.pop("allow_context_recovery", None)
        return data

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)

    @model_validator(mode="after")
    def validate_observations(self) -> Self:
        if self.schema_version < 5 and (
            self.task_model_view is not None or self.allow_context_recovery
        ):
            raise ValueError("model task views and explicit recovery flags require request v5")
        if self.schema_version == 5:
            if self.task_model_view is None or self.task_observation is not None:
                raise ValueError("request v5 requires a model view instead of the full observation")
            source = self.task_model_view.source
            if (
                source.version.task_revision != self.task.revision
                or source.task_sha256
                != hashlib.sha256(self.task.model_dump_json().encode()).hexdigest()
            ):
                raise ValueError("task model view belongs to another task")
            if (
                len(json.dumps(self.instructions, ensure_ascii=False).encode())
                > self.task_model_view.max_instruction_bytes
            ):
                raise ValueError("instructions exceed the task view growth bound")
        if not self.recovery_enabled and isinstance(self.control, RecoveryNotice):
            raise ValueError("recovery feedback requires ControlRequest v4")
        validate_turn_feedback(self.task, self.history, self.feedback)
        validate_task_observation(self.task, self.task_observation)
        if (
            self.control is not None
            and len(self.control.model_dump_json().encode()) > CONTROL_FEEDBACK_BYTES
        ):
            raise ValueError("control feedback exceeds its reserved channel")
        return self


class BatchAdmitted(BaseModel):
    """Admit a batch with per-call feedback proofs and, in v4, a narrower read scope."""

    model_config = ContractModel.model_config
    schema_version: Literal[1, 2, 3, 4] = 1
    kind: Literal["batch_admitted"] = "batch_admitted"
    reserved_bytes: int = Field(gt=0)
    budget_bytes: int = Field(gt=0)
    readable_call_ids: tuple[NonBlankString, ...]
    bounds: FeedbackBounds
    action_value_context: ActionValueContext | None = None
    evidence_access: EvidenceAccessView | None = None
    feedback_envelopes: tuple[FeedbackEnvelopeBound, ...] = ()

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)

    @model_serializer(mode="wrap")
    def preserve_legacy_wire(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data = handler(self)
        if self.schema_version == 1:
            data.pop("evidence_access", None)
        if self.schema_version < 3:
            data.pop("feedback_envelopes", None)
        return data

    @model_validator(mode="after")
    def validate_budget(self) -> Self:
        if self.schema_version == 1 and self.evidence_access is not None:
            raise ValueError("admission v1 cannot carry an evidence access view")
        if self.schema_version in (2, 4) and self.evidence_access is None:
            raise ValueError(f"admission v{self.schema_version} requires an evidence access view")
        if self.schema_version < 3 and self.feedback_envelopes:
            raise ValueError("legacy admission cannot carry feedback envelopes")
        if self.schema_version >= 3 and not self.feedback_envelopes:
            raise ValueError("admission requires feedback envelopes")
        if self.schema_version == 4 and len(self.feedback_envelopes) != 1:
            raise ValueError("narrowed admission requires exactly one feedback envelope")
        if self.evidence_access is not None and self.readable_call_ids != tuple(
            a.call_id for a in self.evidence_access.artifacts
        ):
            raise ValueError("readable identities disagree with the evidence access view")
        if self.reserved_bytes > self.budget_bytes:
            raise ValueError("admission exceeds feedback budget")
        if len(set(self.readable_call_ids)) != len(self.readable_call_ids):
            raise ValueError("readable identities must be unique")
        envelope_ids = tuple(item.call_id for item in self.feedback_envelopes)
        if len(set(envelope_ids)) != len(envelope_ids):
            raise ValueError("feedback envelope identities must be unique")
        if any(item.max_exchange_bytes > self.reserved_bytes for item in self.feedback_envelopes):
            raise ValueError("feedback envelope exceeds the admitted reservation")
        return self


class BatchRejected(BaseModel):
    model_config = ContractModel.model_config
    schema_version: Literal[1, 2] = 1
    kind: Literal["batch_rejected"] = "batch_rejected"
    notice: AdmissionNotice
    read_prediction: ReadRetryPrediction | None = None

    @model_serializer(mode="wrap")
    def preserve_v1(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data = handler(self)
        if self.schema_version == 1:
            data.pop("read_prediction", None)
        return data

    @model_validator(mode="after")
    def validate_prediction(self) -> Self:
        if (self.schema_version == 2) != (self.read_prediction is not None):
            raise ValueError("read prediction requires rejection v2")
        if self.read_prediction is not None and (
            self.notice.reason != "feedback_budget" or self.notice.retry_read is None
        ):
            raise ValueError("read prediction requires a concrete budget retry")
        return self

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)


class ModelOutputRejected(ContractModel):
    """Persist a rejected response without retaining its private model content."""

    kind: Literal["model_output_rejected"] = "model_output_rejected"
    task_revision: int = Field(ge=1)
    failure_ordinal: int = Field(ge=1)
    disposition: Literal["retry", "terminate"]
    diagnostic: ModelOutputDiagnostic


class VerificationStarted(ContractModel):
    kind: Literal["verification_started"] = "verification_started"
    policy_version: NonBlankString


class CompletionAssessment(ContractModel):
    task_revision: int = Field(ge=1)
    policy_version: NonBlankString
    candidate_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    decision: CompletionDecision
    evidence_call_ids: tuple[NonBlankString, ...] = ()

    @model_validator(mode="after")
    def validate_evidence(self) -> Self:
        if len(set(self.evidence_call_ids)) != len(self.evidence_call_ids):
            raise ValueError("completion evidence must be unique")
        if isinstance(self.decision, CompletionRepair) and not set(
            self.decision.reusable_call_ids
        ) <= set(self.evidence_call_ids):
            raise ValueError("reusable calls must have been read by the completion policy")
        return self


class CompletionChecked(ContractModel):
    kind: Literal["completion_checked"] = "completion_checked"
    assessment: CompletionAssessment


class CompletionDiscarded(ContractModel):
    kind: Literal["completion_discarded"] = "completion_discarded"
    reason: Literal["task_changed"] = "task_changed"


class FinalizationStarted(ContractModel):
    """Enter bounded synthesis without authorizing a candidate for publication."""

    kind: Literal["finalization_started"] = "finalization_started"
    task_revision: int = Field(ge=1)
    policy_version: NonBlankString
    mode: Literal["complete", "limited"]
    reason: Literal["evidence_ready", "resource_reserve", "tool_budget", "model_timeout"]
    evidence_call_ids: tuple[NonBlankString, ...] = ()
    missing_need_ids: tuple[NonBlankString, ...] = ()


class ProgressAssessed(ContractModel):
    """Persist the full signal vector before its compact control projection is consumed."""

    kind: Literal["progress_assessed"] = "progress_assessed"
    assessment: ProgressAssessment


class ActionInterventionChecked(BaseModel):
    """Bind a policy verdict to the current task, proposal and progress snapshot."""

    model_config = ContractModel.model_config
    schema_version: Literal[1, 2, 3] = 1
    kind: Literal["action_intervention_checked"] = "action_intervention_checked"
    task_revision: int = Field(ge=1)
    policy_version: NonBlankString
    proposal_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    progress_assessment_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    action_value_context: ActionValueContext | None = None
    action_value_state_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    navigation_proof: EvidenceNavigationProof | None = None
    evidence_access_proof: EvidenceAccessProof | None = None
    prior_reconsiderations: int = Field(ge=0)
    decision: InterventionDecision

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)

    @model_serializer(mode="wrap")
    def preserve_legacy_wire(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data = handler(self)
        if self.schema_version == 1:
            data.pop("navigation_proof", None)
            data.pop("evidence_access_proof", None)
        elif self.schema_version == 2:
            data.pop("evidence_access_proof", None)
        else:
            data.pop("navigation_proof", None)
        return data

    @model_validator(mode="after")
    def bind_assessment(self) -> Self:
        if (self.schema_version == 2) != (self.navigation_proof is not None):
            raise ValueError("legacy navigation proof requires intervention schema version 2")
        if (self.schema_version == 3) != (self.evidence_access_proof is not None):
            raise ValueError("evidence access proof requires intervention schema version 3")
        if self.navigation_proof is not None and self.evidence_access_proof is not None:
            raise ValueError("intervention can carry only one evidence proof")
        if self.navigation_proof is not None and (
            self.navigation_proof.task_revision != self.task_revision
            or self.navigation_proof.proposal_sha256 != self.proposal_sha256
        ):
            raise ValueError("navigation proof does not bind the intervention proposal")
        if self.evidence_access_proof is not None and (
            self.evidence_access_proof.task_revision != self.task_revision
            or self.evidence_access_proof.proposal_sha256 != self.proposal_sha256
        ):
            raise ValueError("evidence access proof does not bind the intervention proposal")
        has_assessment = self.progress_assessment_sha256 is not None
        if self.decision.trigger == "assessment_unavailable" and has_assessment:
            raise ValueError("intervention trigger contradicts assessment availability")
        if self.decision.trigger != "assessment_unavailable" and not has_assessment:
            raise ValueError("assessed intervention trigger requires a progress assessment")
        value_fields = (
            self.action_value_context is not None and self.action_value_state_sha256 is not None
        )
        if (self.action_value_context is None) != (self.action_value_state_sha256 is None):
            raise ValueError("action-value intervention inputs must be complete")
        if self.decision.value_estimate is not None:
            value_context = self.action_value_context
            if not value_fields or (
                self.decision.value_estimate.value_key_sha256
                != (value_context.value_key_sha256 if value_context is not None else None)
            ):
                raise ValueError("action-value estimate does not bind the candidate context")
        return self


type ControlData = Annotated[
    RunStarted
    | TaskRevised
    | ContextSelected
    | ModelStarted
    | ModelOutputRejected
    | DecisionDiscarded
    | TurnDecided
    | RecoveryResolved
    | ActionInterventionChecked
    | BatchAdmitted
    | BatchRejected
    | ToolStarted
    | ToolRecorded
    | CallSkipped
    | TurnSettled
    | ProgressAssessed
    | VerificationStarted
    | CompletionChecked
    | CompletionDiscarded
    | FinalizationStarted
    | RunEnded,
    Field(discriminator="kind"),
]


class ControlEvent(BaseModel):
    """v3 log distinguishes model proposals, admitted calls and accepted completion."""

    model_config = ContractModel.model_config
    schema_version: Literal[3, 4] = 3
    run_id: NonBlankString
    sequence: int = Field(ge=1)
    step_id: NonBlankString | None = None
    attempt_id: NonBlankString | None = None
    occurred_at: datetime
    data: ControlData

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)

    @field_validator("occurred_at")
    @classmethod
    def validate_time(cls, value: datetime) -> datetime:
        return ExecutionEvent.validate_time(value)

    @model_validator(mode="after")
    def validate_identity(self) -> Self:
        if self.schema_version < 4 and (
            isinstance(self.data, RecoveryResolved)
            or (isinstance(self.data, RunStarted) and self.data.schema_version != 1)
            or (
                isinstance(self.data, ContextSelected)
                and (
                    self.data.schema_version not in (1, 3) or self.data.recovery_sha256 is not None
                )
            )
            or (isinstance(self.data, TurnDecided) and self.data.turn.schema_version == 2)
        ):
            raise ValueError("recovery facts require ControlEvent v4")
        if (
            self.schema_version == 4
            and isinstance(self.data, RunStarted)
            and self.data.schema_version != 2
        ):
            raise ValueError("recovery journal requires bound configuration")
        if (
            self.schema_version == 4
            and isinstance(self.data, ContextSelected)
            and (self.data.schema_version not in (2, 3) or self.data.recovery_sha256 is None)
        ):
            raise ValueError("recovery journal requires a recovery-bound context")
        if self.attempt_id is not None and self.step_id is None:
            raise ValueError("attempt identity requires a step")
        return self


class RunReport(BaseModel):
    """v3 task outcome is derived from an accepted assessment, not model self-report."""

    model_config = ContractModel.model_config
    schema_version: Literal[3] = 3
    execution: AgentResult
    assessment: CompletionAssessment | None = None

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_version_type(cls, value: object) -> object:
        return ContractModel.validate_version_type(value)

    task_outcome: Literal["verified", "unverified", "unverifiable"] = "unverified"

    @model_validator(mode="after")
    def validate_completion(self) -> Self:
        expected = "unverified"
        if self.execution.status is not RunStatus.COMPLETED and self.assessment is not None:
            raise ValueError("unfinished execution cannot publish an accepted assessment")
        if self.execution.status is RunStatus.COMPLETED:
            if self.assessment is None or isinstance(self.assessment.decision, CompletionRepair):
                raise ValueError("completed execution requires an accepted completion assessment")
            if isinstance(self.assessment.decision, CompletionAccept):
                expected = self.assessment.decision.outcome
            else:
                expected = "unverifiable"
            candidate = FinishAction(output=self.execution.output or "")
            if (
                self.assessment.candidate_sha256
                != hashlib.sha256(candidate.model_dump_json().encode()).hexdigest()
            ):
                raise ValueError("assessment does not bind the completed candidate")
        if self.task_outcome != expected:
            raise ValueError("task outcome contradicts its accepted assessment")
        return self

    @classmethod
    def from_execution(
        cls, execution: AgentResult, assessment: CompletionAssessment | None
    ) -> Self:
        outcome: Literal["verified", "unverified", "unverifiable"] = "unverified"
        if execution.status is RunStatus.COMPLETED and assessment is not None:
            decision = assessment.decision
            outcome = decision.outcome if isinstance(decision, CompletionAccept) else "unverifiable"
        return cls(execution=execution, assessment=assessment, task_outcome=outcome)

    @property
    def status(self) -> RunStatus:
        return self.execution.status

    @property
    def run_id(self) -> str:
        return self.execution.run_id

    @property
    def output(self) -> str | None:
        return self.execution.output

    @property
    def error(self) -> RunError | None:
        return self.execution.error
