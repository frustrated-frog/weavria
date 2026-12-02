"""Evidence-grounded information requirements above accepted Runtime facts."""

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from enum import StrEnum
from typing import Annotated, Literal, Protocol, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    StringConstraints,
    model_serializer,
    model_validator,
)

from weavria.artifacts import ArtifactSnapshot
from weavria.core import (
    ArtifactRef,
    ErrorCategory,
    ToolFailedObservation,
    ToolRecord,
    task_view_digest,
)
from weavria.tools import resolve_pointer

from .located_read import (
    LocatedReadPlan,
    LookupReplan,
    contains_query_term,
    field_at,
    repair_choices,
)
from .outcome_contracts import CapabilityOutcome
from .targets import EvidenceTargetBinding, MaterialContract, TargetedContract, same_target_value

_Identifier = Annotated[
    str,
    StringConstraints(min_length=1, max_length=128, pattern=r"^[a-zA-Z][a-zA-Z0-9_.:-]*$"),
]
_Reference = Annotated[str, StringConstraints(min_length=1, max_length=256, pattern=r"\S")]
_Text = Annotated[str, StringConstraints(min_length=1, max_length=1024, pattern=r"\S")]


class _SemanticContract(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        revalidate_instances="always",
        allow_inf_nan=False,
    )
    schema_version: Literal[1] = 1


class NeedStatus(StrEnum):
    PENDING = "pending"
    ACQUIRING = "acquiring"
    PARTIAL = "partial"
    ACQUIRED = "acquired"
    SATISFIED = "satisfied"
    STALE = "stale"
    CONTRADICTED = "contradicted"
    UNAVAILABLE = "unavailable"


class EvidenceParameterMatch(_SemanticContract):
    """Trusted input selector copied from one adapter-owned evidence surface."""

    input_pointer: str = Field(pattern=r"^(|/.*)$", max_length=256)
    allowed_values: tuple[JsonValue, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def validate_values(self) -> Self:
        encoded = tuple(
            json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for value in self.allowed_values
        )
        if len(encoded) != len(set(encoded)):
            raise ValueError("evidence parameter match values must be unique")
        return self


class EvidenceMatchPlan(MaterialContract):
    """Executable applicability contract derived from a trusted capability profile."""

    plan_id: _Identifier
    producer_name: _Identifier
    producer_version: _Reference
    profile_version: _Reference
    surface_id: _Identifier
    required_fields: tuple[str, ...] = Field(min_length=1, max_length=16)
    parameter_matches: tuple[EvidenceParameterMatch, ...] = Field(default=(), max_length=8)
    minimum_proof: Literal["scoped_semantic", "scoped_structural"] = "scoped_semantic"
    schema_version: Literal[1, 2, 3] = 1
    target_bindings: tuple[EvidenceTargetBinding, ...] = Field(default=(), max_length=8)

    @model_serializer(mode="wrap")
    def preserve_v1_wire(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data = handler(self)
        if self.schema_version == 1:
            data.pop("target_bindings", None)
        return data

    @model_validator(mode="after")
    def validate_plan(self) -> Self:
        if self.minimum_proof == "scoped_structural" and (
            self.schema_version != 3 or not self.target_bindings
        ):
            raise ValueError("material evidence requires a v3 request-bound plan")
        if self.target_bindings and self.schema_version < 2:
            raise ValueError("target bindings require EvidenceMatchPlan v2")
        if len(set(self.required_fields)) != len(self.required_fields):
            raise ValueError("evidence match fields must be unique")
        if any(pointer and not pointer.startswith("/") for pointer in self.required_fields):
            raise ValueError("evidence match fields must be JSON Pointers")
        pointers = [item.input_pointer for item in self.parameter_matches]
        if len(pointers) != len(set(pointers)):
            raise ValueError("evidence parameter matches must be unique")
        return self


class InformationRequirement(MaterialContract):
    """Stable definition of a fact dependency; mutable state lives in the ledger."""

    schema_version: Literal[1, 2, 3] = 1
    located_read: LocatedReadPlan | None = Field(default=None, exclude_if=lambda v: v is None)
    need_id: _Identifier
    description: _Text
    source: Literal["available_context", "model_knowledge", "external"]
    freshness: Literal["not_applicable", "stable", "current"] = "not_applicable"
    required: bool = True
    required_fields: tuple[str, ...] = Field(default=(), max_length=32)
    capability_names: tuple[_Identifier, ...] = Field(default=(), max_length=16)
    completion_mode: Literal[
        "positive_value_required", "report_findings", "exhaust_bounded_scope"
    ] = "positive_value_required"
    evidence_match_plans: tuple[EvidenceMatchPlan, ...] = Field(default=(), max_length=16)
    minimum_proof: Literal["structural", "semantic", "scoped_semantic", "scoped_structural"] = (
        "structural"
    )
    depends_on: tuple[_Identifier, ...] = Field(default=(), max_length=16)
    origin_ref: _Identifier

    def supports_binding(self, binding: "EvidenceBinding") -> bool:
        """单条来源能否参与本需求的覆盖或重验。全需求的字段覆盖另行归约。"""
        if (
            binding.need_id != self.need_id
            or binding.relation not in {"supports", "partially_supports"}
            or binding.freshness == "stale"
            or (self.freshness == "current" and binding.freshness != "valid")
            or not _proof_at_least(binding.proof_strength, self.minimum_proof)
        ):
            return False
        if self.located_read is not None and (
            binding.evaluator_key != _LocatedReadEvidence.key
            or binding.evaluator_version != str(self.located_read.schema_version)
        ):
            return False
        if not self.evidence_match_plans:
            return binding.match_plan_id is None
        return any(
            plan.plan_id == binding.match_plan_id
            and binding.proof_strength in {plan.minimum_proof, "scoped_semantic"}
            for plan in self.evidence_match_plans
        )

    def covered_by(self, bindings: tuple["EvidenceBinding", ...]) -> bool:
        """Apply this requirement's scope, proof and result contract to selected evidence."""
        return _coverage_in_scope(self, [b for b in bindings if self.supports_binding(b)])[0]

    @model_validator(mode="after")
    def validate_requirement(self) -> Self:
        plan = self.located_read
        if (self.schema_version == 3) != (plan is not None):
            raise ValueError("located read requires requirement v3")
        if plan is not None and (
            self.source != "external"
            or self.freshness == "current"
            or self.completion_mode != "positive_value_required"
            or self.minimum_proof != "structural"
            or self.evidence_match_plans
            or set(self.capability_names) != {plan.locator, plan.reader}
            or set(self.required_fields) != {plan.candidates_output, plan.material_output}
        ):
            raise ValueError("located read requires its exact stable structural acquisition fields")
        if self.freshness == "current" and self.source != "external":
            raise ValueError("current requirements must use an external source")
        if self.source == "external" and self.required and not self.capability_names:
            raise ValueError("required external information needs a capability candidate")
        if len(set(self.required_fields)) != len(self.required_fields):
            raise ValueError("required fields must be unique")
        if any(path and not path.startswith("/") for path in self.required_fields):
            raise ValueError("required fields must be JSON Pointers")
        if len(set(self.capability_names)) != len(self.capability_names):
            raise ValueError("capability candidates must be unique")
        plan_ids = [plan.plan_id for plan in self.evidence_match_plans]
        if len(plan_ids) != len(set(plan_ids)):
            raise ValueError("evidence match plans must be unique")
        if any(
            plan.producer_name not in self.capability_names for plan in self.evidence_match_plans
        ):
            raise ValueError("evidence match plan producer must be a capability candidate")
        material = any(p.minimum_proof == "scoped_structural" for p in self.evidence_match_plans)
        if material or self.minimum_proof == "scoped_structural":
            if not (
                material and self.schema_version == 2 and self.minimum_proof == "scoped_structural"
            ):
                raise ValueError("scoped material requires a v2 requirement and material plan")
        elif self.evidence_match_plans and self.minimum_proof != "scoped_semantic":
            raise ValueError("profile-bound evidence requires scoped semantic proof")
        if self.need_id in self.depends_on or len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError("requirement dependencies must be unique and cannot be self edges")
        return self


class CompletionObligation(TargetedContract):
    """Trusted compilation target for a low-trust completion criterion."""

    required_read: bool = Field(default=False, exclude_if=lambda value: not value)
    obligation_id: _Identifier
    kind: Literal["answer", "need_satisfied", "clarification", "capability_result"]
    need_ids: tuple[_Identifier, ...] = ()
    capability_name: _Identifier | None = None
    required: bool = True
    verifier_key: _Identifier | None = None

    @model_validator(mode="after")
    def validate_obligation(self) -> Self:
        if self.required_read != (self.schema_version == 2) or (
            self.required_read
            and (self.kind != "capability_result" or not self.required or not self.need_ids)
        ):
            raise ValueError("v2 named reads require a capability and linked evidence needs")
        if self.kind == "need_satisfied" and not self.need_ids:
            raise ValueError("need satisfaction obligation requires at least one need")
        if (self.kind == "capability_result") != (self.capability_name is not None):
            raise ValueError("only capability-result obligations name a capability")
        if len(set(self.need_ids)) != len(self.need_ids):
            raise ValueError("obligation need identities must be unique")
        return self


class EvidenceAddress(_SemanticContract):
    producer_run_id: _Reference
    producer_call_id: _Reference
    artifact_id: _Reference
    artifact_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    json_pointer: str = ""
    # Extractors may bind several artifacts to the same independently governed source.
    # Absence means independence is unknown; producer call or artifact identity is not a proxy.
    source_identity_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class EvidenceBinding(_SemanticContract):
    binding_id: _Identifier
    need_id: _Identifier
    addresses: tuple[EvidenceAddress, ...] = Field(min_length=1)
    relation: Literal["supports", "partially_supports", "contradicts", "unknown"]
    evaluator_key: _Identifier
    evaluator_version: _Reference
    missing_fields: tuple[str, ...] = ()
    freshness: Literal["valid", "stale", "unknown"] = "unknown"
    match_plan_id: _Identifier | None = None
    scope_identity_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    proof_strength: Literal["structural", "scoped_structural", "semantic", "scoped_semantic"] = (
        "structural"
    )
    result_kind: Literal["found", "empty", "not_found", "partial"] = "found"
    scope_completeness: Literal["complete", "partial", "unknown"] = "unknown"


class NeedFailure(_SemanticContract):
    call_id: _Reference
    tool_name: _Identifier
    category: ErrorCategory
    retryable: bool
    match_plan_id: _Identifier | None = None
    attempt_identity_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class NeedState(BaseModel):
    model_config = _SemanticContract.model_config
    schema_version: Literal[1, 2, 3] = 2
    lookup_replan: LookupReplan | None = Field(default=None, exclude_if=lambda v: v is None)
    need_id: _Identifier
    status: NeedStatus
    evidence_binding_ids: tuple[_Identifier, ...] = ()
    missing_fields: tuple[str, ...] = ()
    failures: tuple[NeedFailure, ...] = ()
    can_retry: bool = False
    # This describes observed acquisition paths, never absence of the requested data.
    acquisition_status: Literal["open", "retryable", "unavailable", "contract_gap"] = "open"

    @model_validator(mode="after")
    def validate_state(self) -> Self:
        if (self.schema_version == 3) != (self.lookup_replan is not None):
            raise ValueError("lookup replanning state requires NeedState v3")
        if self.lookup_replan and bool(self.evidence_binding_ids) != bool(
            self.lookup_replan.replacement_lookup
        ):
            raise ValueError("lookup repair bindings require the accepted replacement receipt")
        if self.status is NeedStatus.ACQUIRED and self.schema_version == 1:
            raise ValueError("acquired status requires NeedState v2")
        if self.status in {NeedStatus.SATISFIED, NeedStatus.ACQUIRED} and (
            not self.evidence_binding_ids
            or self.missing_fields
            or self.failures
            or self.acquisition_status != "open"
        ):
            raise ValueError("covered need requires evidence and no unresolved acquisition gaps")
        if self.can_retry and not self.failures:
            raise ValueError("retryability requires an observed failure")
        if self.acquisition_status == "retryable" and not self.can_retry:
            raise ValueError("retryable acquisition requires a retryable query")
        if self.acquisition_status in {"unavailable", "contract_gap"} and self.can_retry:
            raise ValueError("terminal acquisition cannot retain a retryable query")
        return self

    @property
    def acquisition_complete(self) -> bool:
        """资料覆盖条件已满足,不代表模型已经提取了答案或完成了分析。"""
        return self.status in {NeedStatus.ACQUIRED, NeedStatus.SATISFIED}


class NeedLedger(BaseModel):
    model_config = _SemanticContract.model_config
    schema_version: Literal[5, 6, 7] = 5
    work_id: _Identifier
    task_revision: int = Field(ge=1)
    frame_revision: int = Field(ge=1)
    evidence_revision: int = Field(ge=1)
    states: tuple[NeedState, ...]
    bindings: tuple[EvidenceBinding, ...] = ()
    probes: tuple["EvidenceProbe", ...] = ()
    capability_outcomes: tuple[CapabilityOutcome, ...] = Field(default=(), max_length=16)

    source_failure_rounds: dict[_Identifier, Literal[1, 2]] = Field(default_factory=dict)
    sources_exhausted: bool = False

    @model_serializer(mode="wrap")
    def preserve_source_tracking_wire(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data = handler(self)
        if self.schema_version == 5:
            data.pop("source_failure_rounds", None)
            data.pop("sources_exhausted", None)
        if self.schema_version < 7:
            data.pop("capability_outcomes", None)
        return data

    @model_validator(mode="after")
    def validate_ledger(self) -> Self:
        if self.schema_version < 7 and (self.schema_version == 6) != bool(
            self.source_failure_rounds
        ):
            raise ValueError("source failure tracking requires a nonempty v6 ledger")
        if (self.schema_version == 7) != bool(self.capability_outcomes):
            raise ValueError("capability outcomes require a nonempty v7 ledger")
        names = [item.capability_name for item in self.capability_outcomes]
        if len(names) != len(set(names)):
            raise ValueError("capability outcome names must be unique")
        if self.sources_exhausted and 2 not in self.source_failure_rounds.values():
            raise ValueError("source exhaustion requires a closed group")
        need_ids = [state.need_id for state in self.states]
        if len(need_ids) != len(set(need_ids)):
            raise ValueError("need ledger states must be unique")
        binding_ids = [binding.binding_id for binding in self.bindings]
        if len(binding_ids) != len(set(binding_ids)):
            raise ValueError("evidence binding identities must be unique")
        if any(binding.need_id not in need_ids for binding in self.bindings):
            raise ValueError("evidence binding references an unknown need")
        probe_ids = [probe.probe_id for probe in self.probes]
        if len(probe_ids) != len(set(probe_ids)):
            raise ValueError("evidence probe identities must be unique")
        if any(probe.need_id not in need_ids for probe in self.probes):
            raise ValueError("evidence probe references an unknown need")
        return self

    def state_for(self, need_id: str) -> NeedState:
        try:
            return next(state for state in self.states if state.need_id == need_id)
        except StopIteration as exc:
            raise KeyError(need_id) from exc

    def mandatory_satisfied(self, requirements: tuple[InformationRequirement, ...]) -> bool:
        required = {
            need.need_id for need in requirements if need.required and need.source == "external"
        }
        return all(self.state_for(need_id).status is NeedStatus.SATISFIED for need_id in required)

    def progress_sha256(self) -> str:
        """Digest effective Need progress and stable sources, ignoring duplicate calls."""
        bindings = {item.binding_id: item for item in self.bindings}
        payload: list[dict[str, object]] = []
        for state in self.states:
            state_payload: dict[str, object] = {
                "need_id": state.need_id,
                "status": state.status.value,
                "missing_fields": state.missing_fields,
                "can_retry": state.can_retry,
                "failures": sorted(
                    {
                        (
                            item.tool_name,
                            item.category.value,
                            item.retryable,
                            *((item.match_plan_id,) if item.match_plan_id is not None else ()),
                        )
                        for item in state.failures
                    }
                ),
                "evidence": sorted(
                    {
                        (
                            bindings[identity].relation,
                            bindings[identity].freshness,
                            bindings[identity].match_plan_id,
                            (
                                None
                                if any(
                                    address.source_identity_sha256 is not None
                                    for address in bindings[identity].addresses
                                )
                                else bindings[identity].scope_identity_sha256
                            ),
                            bindings[identity].proof_strength,
                            bindings[identity].result_kind,
                            bindings[identity].scope_completeness,
                            bindings[identity].missing_fields,
                            tuple(
                                sorted(
                                    {
                                        address.source_identity_sha256
                                        for address in bindings[identity].addresses
                                        if address.source_identity_sha256 is not None
                                    }
                                )
                            ),
                        )
                        for identity in state.evidence_binding_ids
                        if identity in bindings
                    }
                ),
            }
            if state.lookup_replan is not None:
                state_payload["lookup_replan"] = state.lookup_replan.model_dump(mode="json")
            if state.acquisition_status != "open":
                state_payload["acquisition_status"] = state.acquisition_status
            state_probes = tuple(
                probe
                for probe in self.probes
                if probe.need_id == state.need_id
                and probe.status in {"schema_mismatch", "unsupported", "unavailable", "stale"}
            )
            if state_probes:
                state_payload["probes"] = sorted(
                    {
                        (
                            probe.tool_name,
                            probe.status,
                            probe.evaluator_key,
                            probe.evaluator_version,
                            probe.matched_fields,
                            probe.missing_fields,
                            probe.freshness,
                            probe.match_plan_id,
                            probe.scope_identity_sha256,
                            probe.proof_strength,
                            probe.result_kind,
                            probe.scope_completeness,
                            probe.reason_code,
                        )
                        for probe in state_probes
                    }
                )
            payload.append(state_payload)
        if self.source_failure_rounds:
            payload.append(
                {
                    "source_failure_rounds": self.source_failure_rounds,
                    "sources_exhausted": self.sources_exhausted,
                }
            )
        if self.capability_outcomes:
            # 内容相同的新调用不制造成果进展;不可变证据身份仍保留在完整投影中。
            payload.append(
                {
                    "capability_outcomes": [
                        {
                            "capability_name": item.capability_name,
                            "capability_version": item.capability_version,
                            "scope_sha256": item.scope_sha256,
                            "status": item.status,
                            "reason_code": item.reason_code,
                            "verifier_key": item.verifier_key,
                            "verifier_version": item.verifier_version,
                            "evidence_sha256": sorted({ref.sha256 for ref in item.evidence}),
                        }
                        for item in self.capability_outcomes
                    ]
                }
            )
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


class EvidenceProbe(_SemanticContract):
    """One auditable attempt to match a Need against an accepted producer result."""

    probe_id: _Identifier
    need_id: _Identifier
    producer_call_id: _Reference
    tool_name: _Identifier
    artifact_id: _Reference | None = None
    artifact_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    evaluator_key: _Identifier | None = None
    evaluator_version: _Reference | None = None
    status: Literal[
        "matched",
        "partial",
        "schema_mismatch",
        "unsupported",
        "unavailable",
        "stale",
        "not_applicable",
    ]
    matched_fields: tuple[str, ...] = ()
    missing_fields: tuple[str, ...] = ()
    freshness: Literal["valid", "stale", "unknown"] = "unknown"
    match_plan_id: _Identifier | None = None
    scope_identity_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    proof_strength: (
        Literal["structural", "scoped_structural", "semantic", "scoped_semantic"] | None
    ) = None
    result_kind: Literal["found", "empty", "not_found", "partial"] | None = None
    scope_completeness: Literal["complete", "partial", "unknown"] | None = None
    reason_code: _Identifier
    attempt_identity_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def validate_probe(self) -> Self:
        if (self.artifact_id is None) != (self.artifact_sha256 is None):
            raise ValueError("probe artifact identity must be complete")
        if (self.evaluator_key is None) != (self.evaluator_version is None):
            raise ValueError("probe evaluator identity must be complete")
        if self.status == "matched" and self.missing_fields:
            raise ValueError("matched probe cannot retain missing fields")
        return self


def read_contributed_fields(
    record: ToolRecord, ledger: NeedLedger, need_ids: frozenset[str]
) -> bool:
    """核对已授权的读取和当前需求探测是否指向同一份有字段贡献的原件。"""
    artifact = record.artifact
    authorization = record.authorization
    if (
        artifact is None
        or authorization is None
        or not authorization.allowed
        or authorization.normalized_arguments
        or record.poll_after_seconds is not None
    ):
        return False
    return any(
        p.need_id in need_ids
        and p.producer_call_id == artifact.call_id
        and p.tool_name == record.exchange.action.tool_name
        and p.artifact_id == artifact.artifact_id
        and p.artifact_sha256 == artifact.sha256
        and p.status in ("partial", "matched")
        and p.matched_fields
        for p in ledger.probes
    )


def required_read_observed(
    obligation: CompletionObligation, ledger: NeedLedger, records: tuple[ToolRecord, ...]
) -> bool:
    """以同一判据限制提前收尾和最终发布。"""
    needs = frozenset(obligation.need_ids)
    return any(
        r.exchange.action.tool_name == obligation.capability_name
        and read_contributed_fields(r, ledger, needs)
        for r in records
    )


def load_need_ledger(value: str | Mapping[str, object]) -> NeedLedger:
    """Load the current ledger or explicitly upcast earlier persisted shapes."""
    payload = json.loads(value) if isinstance(value, str) else json.loads(json.dumps(value))
    if payload.get("schema_version") == 1:
        payload.setdefault("probes", [])
    if payload.get("schema_version") in {1, 2}:
        payload["schema_version"] = 3
        for binding in payload.get("bindings", []):
            action_seed = json.dumps(
                {
                    "legacy_binding_id": binding["binding_id"],
                    "addresses": binding["addresses"],
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            binding.setdefault(
                "scope_identity_sha256", hashlib.sha256(action_seed.encode()).hexdigest()
            )
            binding.setdefault("match_plan_id", None)
            binding.setdefault("proof_strength", "structural")
            binding.setdefault("result_kind", "found")
            binding.setdefault("scope_completeness", "unknown")
        for probe in payload.get("probes", []):
            probe.setdefault("match_plan_id", None)
            probe.setdefault("scope_identity_sha256", None)
            probe.setdefault("proof_strength", None)
            probe.setdefault("result_kind", None)
            probe.setdefault("scope_completeness", None)
    if payload.get("schema_version") == 3:
        # Historical judgments and their progress digest stay intact. Missing attempt
        # attribution is unknown; only a fresh projection can establish V4 availability.
        payload["schema_version"] = 4
    if payload.get("schema_version") == 4:
        # 保留旧判断和 progress digest,避免读取历史快照时暗改 Frame 的绑定。
        # 下一次 resolve 才按新规则重新判断,并推进 evidence_revision。
        payload["schema_version"] = 5
        for state in payload.get("states", []):
            state.setdefault("schema_version", 1)
    return NeedLedger.model_validate_json(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )


class EvidenceEvaluation(_SemanticContract):
    """One extractor's auditable judgment over one accepted artifact."""

    relation: Literal["supports", "partially_supports", "contradicts", "unknown"]
    pointers: tuple[str, ...] = ("",)
    missing_fields: tuple[str, ...] = ()
    freshness: Literal["valid", "stale", "unknown"] = "unknown"
    source_identity_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    scope_identity_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    proof_strength: Literal["structural", "semantic"] = "structural"
    result_kind: Literal["found", "empty", "not_found", "partial"] = "found"
    scope_completeness: Literal["complete", "partial", "unknown"] = "unknown"


class EvidenceExtractor(Protocol):
    """Application-extensible evidence semantics; it never authorizes a tool call."""

    @property
    def key(self) -> str: ...

    @property
    def version(self) -> str: ...

    def supports(self, requirement: InformationRequirement, record: ToolRecord) -> bool: ...

    async def evaluate(
        self,
        requirement: InformationRequirement,
        record: ToolRecord,
        snapshot: ArtifactSnapshot,
    ) -> EvidenceEvaluation: ...


class StructuralEvidenceExtractor:
    """Deterministic field coverage for generic JSON artifacts."""

    key = "structural-json"
    version = "1"

    def supports(self, requirement: InformationRequirement, record: ToolRecord) -> bool:
        return record.exchange.action.tool_name in requirement.capability_names

    async def evaluate(
        self,
        requirement: InformationRequirement,
        record: ToolRecord,
        snapshot: ArtifactSnapshot,
    ) -> EvidenceEvaluation:
        missing: list[str] = []
        present: list[str] = []
        values: list[object] = []
        for pointer in requirement.required_fields or ("",):
            try:
                value = resolve_pointer(snapshot.value, pointer)
            except (KeyError, IndexError, ValueError):
                missing.append(pointer)
            else:
                present.append(pointer)
                values.append(value)
        freshness: Literal["valid", "unknown"] = (
            "valid" if requirement.freshness != "current" else "unknown"
        )
        if missing and present:
            relation = "partially_supports"
        elif missing:
            relation = "unknown"
        elif freshness == "unknown":
            relation = "partially_supports"
            missing.append("$freshness")
        else:
            relation = "supports"
        if missing and present:
            result_kind: Literal["found", "empty", "partial"] = "partial"
        elif values and all(_is_empty_evidence_value(value) for value in values):
            result_kind = "empty"
        else:
            result_kind = "found"
        return EvidenceEvaluation(
            relation=relation,
            pointers=tuple(present),
            missing_fields=tuple(missing),
            freshness=freshness,
            proof_strength="structural",
            result_kind=result_kind,
            scope_completeness="unknown",
        )


ArtifactReader = Callable[[str], Awaitable[ArtifactSnapshot]]


class _LocatedReadEvidence:
    """一个需求的一次归约私有此索引。只让随后实际读到同一标识的回执加入定位范围。"""

    key = "located-read"

    def __init__(self, plan: LocatedReadPlan, alternatives: tuple[str, ...]) -> None:
        self.plan = plan
        self.version = str(plan.schema_version)
        self.alternatives = alternatives
        self.replan: LookupReplan | None = None
        self.original_found = False
        self.locations: dict[str, tuple[str, str]] = {}

    def supports(self, requirement: InformationRequirement, record: ToolRecord) -> bool:
        auth = record.authorization
        # v1 只连接单一规范输入。额外的租户、版本或过滤条件可能改变同名标识的含义。
        if auth is None or not auth.allowed or len(auth.normalized_arguments) != 1:
            return False
        name = record.exchange.action.tool_name
        plan = self.plan
        return (
            name == plan.locator
            and auth.tool_version == plan.locator_version
            and self.accepts_query(field_at(auth.normalized_arguments, plan.query_input), record)
        ) or (name == plan.reader and auth.tool_version == plan.reader_version)

    def accepts_query(self, query: JsonValue, record: ToolRecord) -> bool:
        repair = self.replan
        if (
            repair is None
            or record.artifact is None
            or record.artifact.run_id != repair.empty_lookup.run_id
        ):
            return query == self.plan.query
        if repair.replacement_lookup is not None:
            # 已选中的唯一回执固定本次修订的来源。后续重复检索不能暗中换掉它。
            return False
        return query == self.plan.query or query in self.alternatives

    def _locate(self, ref: ArtifactRef, query: JsonValue, candidates: JsonValue) -> str | None:
        """按接受顺序消化一个搜索结果, 唯一定位成功时固定后续读取使用的范围。"""
        self.locations.pop(ref.run_id, None)
        if query == self.plan.query:
            if candidates == []:
                if self.alternatives and not self.original_found and self.replan is None:
                    self.replan = LookupReplan(empty_lookup=ref)
                return None
            # 歧义或无法解释的原始结果不支持放宽。稳定目录中的空回执才能启动修订。
            self.original_found = True
            self.replan = None
        if not isinstance(candidates, list) or len(candidates) != 1:
            return None
        identity = candidates[0]
        if not isinstance(identity, str) or not identity:
            return None

        scope: list[JsonValue] = [ref.run_id, self.plan.model_dump(mode="json"), identity]
        if query != self.plan.query:
            # 宿主的搜索可能也匹配正文, 不能把正文巧合出现的词当作来源标识。
            if (
                self.replan is None
                or not isinstance(query, str)
                or not contains_query_term(identity, query)
            ):
                return None
            self.replan = LookupReplan(
                empty_lookup=self.replan.empty_lookup,
                replacement_query=query,
                replacement_lookup=ref,
            )
            scope.append(self.replan.model_dump(mode="json"))
        digest = task_view_digest(scope)
        self.locations[ref.run_id] = identity, digest
        return digest

    async def evaluate(
        self, requirement: InformationRequirement, record: ToolRecord, snapshot: ArtifactSnapshot
    ) -> EvidenceEvaluation:
        plan = self.plan
        ref = snapshot.reference
        if ref != record.artifact or ref.call_id != record.exchange.action.call_id:
            raise ValueError("located read snapshot differs from accepted receipt")
        value = snapshot.value
        if record.exchange.action.tool_name == plan.locator:
            assert record.authorization is not None
            query = field_at(record.authorization.normalized_arguments, plan.query_input)
            candidates = field_at(value, plan.candidates_output)
            scope = self._locate(ref, query, candidates)
            if self.replan is not None and candidates == []:
                # 空目录结果是有效的搜索反馈, 但没有候选字段可以绑定到正文。
                return EvidenceEvaluation(
                    relation="unknown",
                    pointers=(),
                    freshness="valid",
                    missing_fields=requirement.required_fields,
                    result_kind="empty",
                )
            if scope is not None:
                return EvidenceEvaluation(
                    relation="partially_supports",
                    freshness="valid",
                    pointers=(plan.candidates_output,),
                    missing_fields=(plan.material_output,),
                    scope_identity_sha256=scope,
                )
        else:
            identity = field_at(value, plan.identity_output)
            auth = record.authorization
            if (
                isinstance(identity, str)
                and auth is not None
                and identity == field_at(auth.normalized_arguments, plan.identity_input)
                and (location := self.locations.get(ref.run_id)) is not None
                and location[0] == identity
                and not _is_empty_evidence_value(field_at(value, plan.material_output))
            ):
                return EvidenceEvaluation(
                    relation="partially_supports",
                    freshness="valid",
                    pointers=(plan.material_output,),
                    missing_fields=(plan.candidates_output,),
                    scope_identity_sha256=location[1],
                )
        return EvidenceEvaluation(
            relation="unknown", pointers=(), missing_fields=requirement.required_fields
        )


class EvidenceResolver:
    """Project accepted ToolRecords into reproducible Need state."""

    def __init__(self, extractors: tuple[EvidenceExtractor, ...] = ()) -> None:
        self._extractors = (*extractors, StructuralEvidenceExtractor())

    @property
    def version(self) -> str:
        strategies = ",".join(f"{item.key}@{item.version}" for item in self._extractors)
        return f"evidence-resolver/10[{strategies}]"

    async def resolve(
        self,
        *,
        work_id: str,
        task_revision: int,
        frame_revision: int,
        requirements: tuple[InformationRequirement, ...],
        records: tuple[ToolRecord, ...],
        read_artifact: ArtifactReader,
        previous: NeedLedger | None = None,
    ) -> NeedLedger:
        _validate_requirement_graph(requirements)
        bindings: list[EvidenceBinding] = []
        probes: list[EvidenceProbe] = []
        states: list[NeedState] = []
        alternatives = repair_choices(
            (r.need_id, r.located_read) for r in requirements if r.located_read is not None
        )
        if alternatives and len({r.artifact.run_id for r in records if r.artifact}) > 1:
            # 公共归约入口也可能收到混合历史。负证据只能修订同一次 Run 的定位假设。
            alternatives.clear()
        for requirement in requirements:
            # 两阶段计划独占本需求的结构判定。通用字段提取器没有查询与规范身份信息。
            located = (
                _LocatedReadEvidence(
                    requirement.located_read, alternatives.get(requirement.need_id, ())
                )
                if requirement.located_read
                else None
            )
            extractors: tuple[EvidenceExtractor, ...] = (located,) if located else self._extractors
            requirement_bindings: list[EvidenceBinding] = []
            requirement_probes: list[EvidenceProbe] = []
            failures: list[NeedFailure] = []
            for record in records:
                tool_name = record.exchange.action.tool_name
                if tool_name not in requirement.capability_names:
                    continue
                matched_plans = _matching_plans(requirement, record, task_revision)
                if (requirement.evidence_match_plans and not matched_plans) or (
                    located and not located.supports(requirement, record)
                ):
                    requirement_probes.append(
                        _probe(
                            requirement=requirement,
                            record=record,
                            status="not_applicable",
                            reason_code="evidence_scope_mismatch",
                        )
                    )
                    continue
                applicable_plans: tuple[EvidenceMatchPlan | None, ...] = (
                    tuple(matched_plans) if matched_plans else (None,)
                )
                observation = record.exchange.observation
                if isinstance(observation, ToolFailedObservation):
                    for plan in applicable_plans:
                        failures.append(
                            NeedFailure(
                                call_id=observation.call_id,
                                tool_name=observation.tool_name,
                                category=observation.error.category,
                                retryable=observation.error.retryable,
                                match_plan_id=plan.plan_id if plan is not None else None,
                                attempt_identity_sha256=_attempt_identity(record, plan),
                            )
                        )
                        requirement_probes.append(
                            _probe(
                                requirement=requirement,
                                record=record,
                                status="unavailable",
                                reason_code="tool_failure",
                                match_plan_id=plan.plan_id if plan is not None else None,
                                attempt_identity_sha256=_attempt_identity(record, plan),
                            )
                        )
                    continue
                if record.artifact is None:
                    for plan in applicable_plans:
                        requirement_probes.append(
                            _probe(
                                requirement=requirement,
                                record=record,
                                status="unavailable",
                                reason_code="artifact_missing",
                                match_plan_id=plan.plan_id if plan is not None else None,
                                attempt_identity_sha256=_attempt_identity(record, plan),
                            )
                        )
                    continue
                snapshot = await read_artifact(record.artifact.artifact_id)
                verified_plans: list[EvidenceMatchPlan | None] = []
                for plan in applicable_plans:
                    if plan is not None and not _result_targets_match(plan, snapshot.value):
                        requirement_probes.append(
                            _probe(
                                requirement=requirement,
                                record=record,
                                status="schema_mismatch",
                                reason_code="evidence_target_mismatch",
                                match_plan_id=plan.plan_id,
                                attempt_identity_sha256=_attempt_identity(record, plan),
                            )
                        )
                        continue
                    verified_plans.append(plan)
                applicable_plans = tuple(verified_plans)
                if not applicable_plans:
                    continue
                extractor = next(
                    (
                        candidate
                        for candidate in extractors
                        if candidate.supports(requirement, record)
                    ),
                    None,
                )
                if extractor is None:
                    for plan in applicable_plans:
                        requirement_probes.append(
                            _probe(
                                requirement=requirement,
                                record=record,
                                status="unsupported",
                                reason_code="extractor_unsupported",
                                match_plan_id=plan.plan_id if plan is not None else None,
                                attempt_identity_sha256=_attempt_identity(record, plan),
                            )
                        )
                    continue
                evaluation = await extractor.evaluate(requirement, record, snapshot)
                for plan in applicable_plans:
                    scope_identity = _scope_identity(evaluation, record, plan)
                    proof_strength = _binding_proof(evaluation, plan)
                    scoped_missing_fields = (
                        evaluation.missing_fields
                        if plan is None
                        else tuple(
                            field
                            for field in evaluation.missing_fields
                            if field in plan.required_fields or field.startswith("$")
                        )
                    )
                    if located is not None and evaluation.result_kind == "empty":
                        probe_status, reason_code = "partial", "located_lookup_empty"
                    else:
                        probe_status, reason_code = _probe_result(evaluation)
                    requirement_probes.append(
                        _probe(
                            requirement=requirement,
                            record=record,
                            status=probe_status,
                            reason_code=reason_code,
                            evaluator_key=extractor.key,
                            evaluator_version=extractor.version,
                            matched_fields=evaluation.pointers,
                            missing_fields=scoped_missing_fields,
                            freshness=evaluation.freshness,
                            match_plan_id=plan.plan_id if plan is not None else None,
                            scope_identity_sha256=scope_identity,
                            proof_strength=proof_strength,
                            result_kind=evaluation.result_kind,
                            scope_completeness=evaluation.scope_completeness,
                            attempt_identity_sha256=_attempt_identity(record, plan),
                        )
                    )
                    addresses = tuple(
                        EvidenceAddress(
                            producer_run_id=record.artifact.run_id,
                            producer_call_id=record.artifact.call_id,
                            artifact_id=record.artifact.artifact_id,
                            artifact_sha256=record.artifact.sha256,
                            json_pointer=pointer,
                            source_identity_sha256=evaluation.source_identity_sha256,
                        )
                        for pointer in evaluation.pointers
                    )
                    if not addresses:
                        continue
                    seed = json.dumps(
                        {
                            "need_id": requirement.need_id,
                            "addresses": [address.model_dump(mode="json") for address in addresses],
                            "relation": evaluation.relation,
                            "evaluator": [extractor.key, extractor.version],
                            "match_plan_id": plan.plan_id if plan is not None else None,
                            "scope_identity_sha256": scope_identity,
                            "proof_strength": proof_strength,
                            "result_kind": evaluation.result_kind,
                            "scope_completeness": evaluation.scope_completeness,
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    requirement_bindings.append(
                        EvidenceBinding(
                            binding_id=(
                                f"binding-{hashlib.sha256(seed.encode()).hexdigest()[:24]}"
                            ),
                            need_id=requirement.need_id,
                            addresses=addresses,
                            relation=evaluation.relation,
                            evaluator_key=extractor.key,
                            evaluator_version=extractor.version,
                            missing_fields=scoped_missing_fields,
                            freshness=evaluation.freshness,
                            match_plan_id=plan.plan_id if plan is not None else None,
                            scope_identity_sha256=scope_identity,
                            proof_strength=proof_strength,
                            result_kind=evaluation.result_kind,
                            scope_completeness=evaluation.scope_completeness,
                        )
                    )
            if previous is not None and requirement.located_read is None:
                try:
                    prior_state = previous.state_for(requirement.need_id)
                except KeyError:
                    pass
                else:
                    prior_ids = set(prior_state.evidence_binding_ids)
                    current_binding_ids = {binding.binding_id for binding in requirement_bindings}
                    plan_ids = {
                        plan.plan_id
                        for plan in requirement.evidence_match_plans
                        if all(
                            target.task_revision == task_revision for target in plan.target_bindings
                        )
                    }
                    requirement_bindings.extend(
                        binding
                        for binding in previous.bindings
                        if binding.binding_id in prior_ids
                        and binding.binding_id not in current_binding_ids
                        and (
                            binding.match_plan_id in plan_ids
                            if plan_ids
                            else binding.match_plan_id is None
                        )
                    )
                    current_failure_ids = {
                        (failure.call_id, failure.match_plan_id) for failure in failures
                    }
                    current_call_ids = {record.exchange.action.call_id for record in records}
                    failures.extend(
                        failure
                        for failure in prior_state.failures
                        if (failure.call_id, failure.match_plan_id) not in current_failure_ids
                        and failure.call_id not in current_call_ids
                        and (
                            failure.match_plan_id in plan_ids
                            if plan_ids
                            else failure.match_plan_id is None
                        )
                    )
                    current_probe_ids = {probe.probe_id for probe in requirement_probes}
                    requirement_probes.extend(
                        probe
                        for probe in previous.probes
                        if probe.need_id == requirement.need_id
                        and probe.probe_id not in current_probe_ids
                        and probe.producer_call_id not in current_call_ids
                    )
            bindings.extend(requirement_bindings)
            probes.extend(requirement_probes)
            states.append(
                _reduce_need(
                    requirement,
                    requirement_bindings,
                    failures,
                    requirement_probes,
                    lookup_replan=located.replan if located else None,
                )
            )

        revision = 1
        if previous is not None:
            comparable = previous.model_copy(update={"evidence_revision": 1}).model_dump_json()
            candidate = NeedLedger(
                work_id=work_id,
                task_revision=task_revision,
                frame_revision=frame_revision,
                evidence_revision=1,
                states=tuple(states),
                bindings=tuple(bindings),
                probes=tuple(probes),
            )
            revision = (
                previous.evidence_revision
                if candidate.model_dump_json() == comparable
                else previous.evidence_revision + 1
            )
        return NeedLedger(
            work_id=work_id,
            task_revision=task_revision,
            frame_revision=frame_revision,
            evidence_revision=revision,
            states=tuple(states),
            bindings=tuple(bindings),
            probes=tuple(probes),
        )


def _probe_result(
    evaluation: EvidenceEvaluation,
) -> tuple[
    Literal["matched", "partial", "schema_mismatch", "unsupported", "unavailable", "stale"],
    str,
]:
    if evaluation.freshness == "stale":
        return "stale", "evidence_stale"
    if evaluation.relation == "contradicts":
        return "matched", "evidence_contradicted"
    if evaluation.relation == "supports" and not evaluation.missing_fields:
        return "matched", "evidence_matched"
    if evaluation.pointers:
        return "partial", "evidence_partial"
    if evaluation.missing_fields:
        return "schema_mismatch", "evidence_schema_mismatch"
    return "unsupported", "evidence_unsupported"


def _matching_plans(
    requirement: InformationRequirement,
    record: ToolRecord,
    task_revision: int,
) -> tuple[EvidenceMatchPlan, ...]:
    if not requirement.evidence_match_plans:
        return ()
    authorization = record.authorization
    if authorization is None or not authorization.allowed:
        return ()
    action = record.exchange.action
    matched: list[EvidenceMatchPlan] = []
    for plan in requirement.evidence_match_plans:
        if (
            action.tool_name != plan.producer_name
            or authorization.tool_version != plan.producer_version
        ):
            continue
        if all(
            _parameter_matches(authorization.normalized_arguments, selector)
            for selector in plan.parameter_matches
        ) and all(
            target.task_revision == task_revision
            and _target_input_matches(authorization.normalized_arguments, target)
            for target in plan.target_bindings
        ):
            matched.append(plan)
    return tuple(matched)


def _target_input_matches(arguments: dict[str, JsonValue], target: EvidenceTargetBinding) -> bool:
    try:
        value = resolve_pointer(arguments, target.input_pointer)
    except (KeyError, IndexError, ValueError):
        return False
    return any(same_target_value(value, expected) for expected in target.input_values)


def _result_targets_match(plan: EvidenceMatchPlan, value: JsonValue) -> bool:
    for target in plan.target_bindings:
        try:
            actual = resolve_pointer(value, target.output_pointer)
        except (KeyError, IndexError, ValueError):
            return False
        if not same_target_value(actual, target.canonical_value):
            return False
    return True


def _parameter_matches(arguments: dict[str, JsonValue], selector: EvidenceParameterMatch) -> bool:
    try:
        actual = resolve_pointer(arguments, selector.input_pointer)
    except (KeyError, IndexError, ValueError):
        return False
    actual_json = json.dumps(actual, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return any(
        actual_json == json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for value in selector.allowed_values
    )


def _scope_identity(
    evaluation: EvidenceEvaluation,
    record: ToolRecord,
    plan: EvidenceMatchPlan | None,
) -> str:
    if evaluation.scope_identity_sha256 is not None:
        return evaluation.scope_identity_sha256
    authorization = record.authorization
    payload = {
        "producer_name": record.exchange.action.tool_name,
        "producer_version": authorization.tool_version if authorization is not None else None,
        "normalized_arguments": (
            authorization.normalized_arguments
            if authorization is not None
            else record.exchange.action.arguments
        ),
        "match_plan_id": plan.plan_id if plan is not None else None,
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _attempt_identity(record: ToolRecord, plan: EvidenceMatchPlan | None) -> str:
    """Identify a normalized query independently of call IDs and response contents."""
    authorization = record.authorization
    payload = {
        "producer_name": record.exchange.action.tool_name,
        "producer_version": authorization.tool_version if authorization is not None else None,
        "arguments": (
            authorization.normalized_arguments
            if authorization is not None
            else record.exchange.action.arguments
        ),
        "match_plan_id": plan.plan_id if plan is not None else None,
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _binding_proof(
    evaluation: EvidenceEvaluation,
    plan: EvidenceMatchPlan | None,
) -> Literal["structural", "scoped_structural", "semantic", "scoped_semantic"]:
    if plan is None:
        return evaluation.proof_strength
    if evaluation.proof_strength == "semantic":
        return "scoped_semantic"
    return "scoped_structural"


def _is_empty_evidence_value(value: object) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _probe(
    *,
    requirement: InformationRequirement,
    record: ToolRecord,
    status: Literal[
        "matched",
        "partial",
        "schema_mismatch",
        "unsupported",
        "unavailable",
        "stale",
        "not_applicable",
    ],
    reason_code: str,
    evaluator_key: str | None = None,
    evaluator_version: str | None = None,
    matched_fields: tuple[str, ...] = (),
    missing_fields: tuple[str, ...] = (),
    freshness: Literal["valid", "stale", "unknown"] = "unknown",
    match_plan_id: str | None = None,
    scope_identity_sha256: str | None = None,
    proof_strength: Literal["structural", "scoped_structural", "semantic", "scoped_semantic"]
    | None = None,
    result_kind: Literal["found", "empty", "not_found", "partial"] | None = None,
    scope_completeness: Literal["complete", "partial", "unknown"] | None = None,
    attempt_identity_sha256: str | None = None,
) -> EvidenceProbe:
    artifact = record.artifact
    seed = json.dumps(
        {
            "need_id": requirement.need_id,
            "call_id": record.exchange.action.call_id,
            "status": status,
            "reason_code": reason_code,
            "evaluator": [evaluator_key, evaluator_version],
            "match_plan_id": match_plan_id,
            "scope_identity_sha256": scope_identity_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return EvidenceProbe(
        probe_id=f"probe-{hashlib.sha256(seed.encode()).hexdigest()[:24]}",
        need_id=requirement.need_id,
        producer_call_id=record.exchange.action.call_id,
        tool_name=record.exchange.action.tool_name,
        artifact_id=artifact.artifact_id if artifact is not None else None,
        artifact_sha256=artifact.sha256 if artifact is not None else None,
        evaluator_key=evaluator_key,
        evaluator_version=evaluator_version,
        status=status,
        matched_fields=matched_fields,
        missing_fields=missing_fields,
        freshness=freshness,
        match_plan_id=match_plan_id,
        scope_identity_sha256=scope_identity_sha256,
        proof_strength=proof_strength,
        result_kind=result_kind,
        scope_completeness=scope_completeness,
        reason_code=reason_code,
        attempt_identity_sha256=attempt_identity_sha256,
    )


def _acquisition_status(
    requirement: InformationRequirement,
    failures: list[NeedFailure],
    probes: list[EvidenceProbe],
) -> tuple[Literal["open", "retryable", "unavailable", "contract_gap"], bool]:
    """Keep untried producers open; bound retries within each exact query only.

    A terminal result describes the observed declared paths. Match predicates do
    not enumerate every possible argument, so this is never an absence proof.
    """
    paths = (
        tuple((plan.plan_id, plan.producer_name) for plan in requirement.evidence_match_plans)
        if requirement.evidence_match_plans
        else tuple((None, name) for name in requirement.capability_names)
    )
    statuses: list[Literal["open", "retryable", "unavailable", "contract_gap"]] = []
    for plan_id, tool_name in paths:
        relevant_probes = [
            probe
            for probe in probes
            if probe.match_plan_id == plan_id
            and probe.tool_name == tool_name
            and probe.status != "not_applicable"
            and probe.reason_code != "evidence_scope_mismatch"
            and probe.attempt_identity_sha256 is not None
        ]
        relevant_failures = [
            failure
            for failure in failures
            if failure.match_plan_id == plan_id and failure.tool_name == tool_name
        ]
        if any(probe.status in {"matched", "partial", "stale"} for probe in relevant_probes):
            statuses.append("open")
        attempts: dict[str, list[NeedFailure]] = {}
        for failure in relevant_failures:
            # Old failures have no trustworthy query identity and cannot exhaust a retry scope.
            identity = failure.attempt_identity_sha256 or f"unknown:{failure.call_id}"
            attempts.setdefault(identity, []).append(failure)
        retryable = any(
            any(item.retryable for item in group)
            and not any(not item.retryable for item in group)
            and (
                any(item.attempt_identity_sha256 is None for item in group)
                or len({item.call_id for item in group}) < 2
            )
            for group in attempts.values()
        )
        if retryable:
            statuses.append("retryable")
        elif any(probe.status in {"schema_mismatch", "unsupported"} for probe in relevant_probes):
            statuses.append("contract_gap")
        elif relevant_probes and all(probe.status == "unavailable" for probe in relevant_probes):
            statuses.append("unavailable")
        else:
            statuses.append("open")
    can_retry = "retryable" in statuses
    if not statuses or "open" in statuses:
        return "open", can_retry
    if can_retry:
        return "retryable", True
    if "contract_gap" in statuses:
        return "contract_gap", False
    return "unavailable", False


def _reduce_need(
    requirement: InformationRequirement,
    bindings: list[EvidenceBinding],
    failures: list[NeedFailure],
    probes: list[EvidenceProbe],
    *,
    lookup_replan: LookupReplan | None,
) -> NeedState:
    contradictory = [binding for binding in bindings if binding.relation == "contradicts"]
    stale = [binding for binding in bindings if binding.freshness == "stale"]
    eligible = [
        binding
        for binding in bindings
        if binding.relation in {"supports", "partially_supports"}
        and binding.freshness != "stale"
        and _proof_at_least(binding.proof_strength, requirement.minimum_proof)
    ]
    coverage_complete, missing = _scope_coverage(requirement, eligible)
    acquisition_status, can_retry = _acquisition_status(requirement, failures, probes)
    if contradictory:
        status = NeedStatus.CONTRADICTED
    elif coverage_complete:
        # 字段存在只能证明资料已取得。例如 /text 可同时包含多个问题的原文,
        # 不能让一次读取把它们全部标成已解决。只有语义证据本身覆盖完整需求时
        # 才能给出 satisfied;不能用一条语义 binding 给其余结构覆盖整体升级。
        semantic = [
            binding
            for binding in eligible
            if binding.proof_strength in {"semantic", "scoped_semantic"}
        ]
        status = (
            NeedStatus.SATISFIED
            if _scope_coverage(requirement, semantic)[0]
            else NeedStatus.ACQUIRED
        )
        failures = []
        missing = ()
        acquisition_status, can_retry = "open", False
    elif stale and not eligible:
        status = NeedStatus.STALE
    elif eligible or bindings:
        status = NeedStatus.PARTIAL
    elif acquisition_status in {"retryable", "unavailable"}:
        status = NeedStatus.UNAVAILABLE
    else:
        status = NeedStatus.PENDING
    return NeedState(
        schema_version=3 if lookup_replan else 2,
        lookup_replan=lookup_replan,
        need_id=requirement.need_id,
        status=status,
        evidence_binding_ids=tuple(binding.binding_id for binding in bindings),
        missing_fields=missing,
        failures=tuple(failures),
        can_retry=can_retry,
        acquisition_status=acquisition_status,
    )


def _scope_coverage(
    requirement: InformationRequirement,
    bindings: list[EvidenceBinding],
) -> tuple[bool, tuple[str, ...]]:
    """Cover fields only inside host-declared compatible applicability groups."""
    if not bindings:
        return False, requirement.required_fields
    if requirement.freshness == "current":
        # 逐条验证时效。一个新鲜但字段不全的来源不能为另一份旧材料担保。
        valid = [item for item in bindings if item.freshness == "valid"]
        if len(valid) < len(bindings):
            if _coverage_in_scope(requirement, valid)[0]:
                return True, ()
            # 原文存在但采集时间未知时,补读同一字段无助于恢复。保留真实字段缺口。
            _, missing = _coverage_in_scope(requirement, bindings)
            return False, tuple(dict.fromkeys((*missing, "$freshness")))
    return _coverage_in_scope(requirement, bindings)


def _coverage_in_scope(
    requirement: InformationRequirement, bindings: list[EvidenceBinding]
) -> tuple[bool, tuple[str, ...]]:
    plans = requirement.evidence_match_plans
    if plans:
        all_missing: list[str] = []
        scopes_by_plan: list[set[str]] = []
        for plan in plans:
            # 同一需求可以有不同来源。材料计划可以证明获取原文,其较低门槛
            # 不得使兄弟计划的结构结果成为语义证据。
            plan_bindings = [
                item
                for item in bindings
                if item.match_plan_id == plan.plan_id
                and item.proof_strength in {plan.minimum_proof, "scoped_semantic"}
            ]
            scopes_by_plan.append({item.scope_identity_sha256 for item in plan_bindings})
            complete, missing = _one_scope_covers(
                plan.required_fields,
                plan_bindings,
                completion_mode=requirement.completion_mode,
            )
            # A plan that contains the requirement's complete field contract is an
            # alternative producer. Independently omissible multi-source demands must
            # be separate InformationRequirements; forcing equivalent producers to
            # share one source identity makes valid fallbacks impossible to satisfy.
            if complete and set(requirement.required_fields).issubset(plan.required_fields):
                return True, ()
            if not complete:
                all_missing.extend(missing)
        common_scopes: set[str] = scopes_by_plan[0].copy() if scopes_by_plan else set()
        for plan_scopes in scopes_by_plan[1:]:
            common_scopes.intersection_update(plan_scopes)
        for scope_identity in common_scopes:
            if all(
                _one_scope_covers(
                    plan.required_fields,
                    [
                        item
                        for item in bindings
                        if item.match_plan_id == plan.plan_id
                        and item.proof_strength in {plan.minimum_proof, "scoped_semantic"}
                        and item.scope_identity_sha256 == scope_identity
                    ],
                    completion_mode=requirement.completion_mode,
                )[0]
                for plan in plans
            ):
                return True, ()
        missing = tuple(dict.fromkeys(all_missing))
        if not missing:
            missing = ("$scope",)
        return False, missing
    return _one_scope_covers(
        requirement.required_fields,
        bindings,
        completion_mode=requirement.completion_mode,
    )


def _one_scope_covers(
    required_fields: tuple[str, ...],
    bindings: list[EvidenceBinding],
    *,
    completion_mode: Literal["positive_value_required", "report_findings", "exhaust_bounded_scope"],
) -> tuple[bool, tuple[str, ...]]:
    by_scope: dict[str, list[EvidenceBinding]] = {}
    for binding in bindings:
        by_scope.setdefault(binding.scope_identity_sha256, []).append(binding)
    best_missing: tuple[str, ...] | None = None
    required = set(required_fields)
    absent_everywhere = required.copy()
    fields_together = False
    for scoped in by_scope.values():
        covered = {address.json_pointer for item in scoped for address in item.addresses}
        if len(by_scope) > 1:
            absent_everywhere.difference_update(covered)
            fields_together |= required.issubset(covered)
        declared_gaps = (field for item in scoped for field in item.missing_fields)
        missing = tuple(
            field
            for field in dict.fromkeys((*required_fields, *declared_gaps))
            if field not in covered
        )
        if not missing:
            # 字段齐全后仍可能只看到了第一页或空结果。把尚缺的证明投影到
            # 工作状态, 让修订与收尾能区分范围不足和缺少正值。不能跨范围凑证明。
            if not _scope_result_can_complete(completion_mode, scoped):
                missing = ("$result" if completion_mode == "positive_value_required" else "$scope",)
            elif required_fields or any(item.relation == "supports" for item in scoped):
                return True, ()
            else:
                missing = ("$proof",)
        if best_missing is None or len(missing) < len(best_missing):
            best_missing = missing
    # 最近的范围仍缺这些字段, 但它们可能分别出现在别的来源。并集只用来解释
    # 拒绝原因。取得资格的仍必须是上面同一范围中的回执, 包括结果与时效检查。
    if best_missing and len(by_scope) > 1 and not absent_everywhere and not fields_together:
        return False, tuple(dict.fromkeys((*best_missing, "$scope")))
    return False, best_missing if best_missing is not None else required_fields


def _proof_at_least(
    actual: Literal["structural", "scoped_structural", "semantic", "scoped_semantic"],
    required: Literal["structural", "scoped_structural", "semantic", "scoped_semantic"],
) -> bool:
    ranks = {
        "structural": 0,
        "scoped_structural": 1,
        "semantic": 2,
        "scoped_semantic": 3,
    }
    return ranks[actual] >= ranks[required]


def _scope_result_can_complete(
    mode: Literal["positive_value_required", "report_findings", "exhaust_bounded_scope"],
    bindings: list[EvidenceBinding],
) -> bool:
    if mode == "positive_value_required":
        return any(item.result_kind in {"found", "partial"} for item in bindings)
    if mode == "report_findings":
        return any(
            item.result_kind in {"found", "partial"} or item.scope_completeness == "complete"
            for item in bindings
        )
    return any(item.scope_completeness == "complete" for item in bindings)


def _validate_requirement_graph(requirements: tuple[InformationRequirement, ...]) -> None:
    graph = {requirement.need_id: requirement.depends_on for requirement in requirements}
    if len(graph) != len(requirements):
        raise ValueError("requirement identities must be unique")
    if any(dependency not in graph for edges in graph.values() for dependency in edges):
        raise ValueError("requirement dependency references an unknown need")
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str) -> None:
        if node in visiting:
            raise ValueError("requirement dependency graph must be acyclic")
        if node in visited:
            return
        visiting.add(node)
        for dependency in graph[node]:
            visit(dependency)
        visiting.remove(node)
        visited.add(node)

    for node in graph:
        visit(node)


def stable_identifier(prefix: str, payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"{prefix}-{hashlib.sha256(encoded.encode()).hexdigest()[:24]}"
