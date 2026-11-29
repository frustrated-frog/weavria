import asyncio
import hashlib
import json
from typing import Literal

import pytest
from pydantic import BaseModel

from weavria.artifacts import ArtifactSnapshot, InMemoryArtifactStore
from weavria.core import (
    ErrorCategory,
    RunError,
    ToolCallAction,
    ToolExchange,
    ToolFailedObservation,
    ToolRecord,
)
from weavria.harness import (
    EvidenceEvaluation,
    EvidenceMatchPlan,
    EvidenceParameterMatch,
    EvidenceResolver,
    InformationRequirement,
    NeedStatus,
    load_need_ledger,
)
from weavria.harness.continuation_evidence import reconcile_evidence
from weavria.tools import (
    ReadOnlyPolicy,
    ToolContext,
    ToolExecutor,
    ToolFault,
    ToolRegistry,
    TypedTool,
)


class _Input(BaseModel):
    key: str


class _Output(BaseModel):
    value: str
    source_time: str | None = None


async def _fetch(arguments: _Input, context: ToolContext) -> _Output:
    return _Output(value=f"value:{arguments.key}", source_time="2026-10-17T00:00:00Z")


def _requirement(
    *,
    need_id: str = "need-a",
    required_fields: tuple[str, ...] = ("/value",),
    freshness: Literal["stable", "current"] = "stable",
    depends_on: tuple[str, ...] = (),
) -> InformationRequirement:
    return InformationRequirement(
        need_id=need_id,
        description="Retrieve the requested value",
        source="external",
        freshness=freshness,
        required_fields=required_fields,
        capability_names=("fetch",),
        depends_on=depends_on,
        origin_ref="origin-a",
    )


async def _success_record() -> tuple[InMemoryArtifactStore, ToolRecord]:
    store, records = await _success_records()
    return store, records[0]


async def _success_records() -> tuple[InMemoryArtifactStore, tuple[ToolRecord, ...]]:
    store = InMemoryArtifactStore()
    tool = TypedTool(
        name="fetch",
        version="1",
        description="Fetch one value",
        input_type=_Input,
        output_type=_Output,
        execute=_fetch,
    )
    executor = ToolExecutor("run-1", ToolRegistry((tool,)), store, ReadOnlyPolicy())
    records = tuple(
        [
            await executor.execute(
                ToolCallAction(
                    call_id=f"call-{index}",
                    tool_name="fetch",
                    arguments={"key": key},
                ),
                max_duration=1,
            )
            for index, key in enumerate(("a", "b"), start=1)
        ]
    )
    return store, records


class _ProgressiveExtractor:
    key = "progressive"
    version = "1"

    def __init__(self, *, complete_second: bool, shared_scope: bool = False) -> None:
        self._complete_second = complete_second
        self._shared_scope = shared_scope

    def supports(self, requirement: InformationRequirement, record: ToolRecord) -> bool:
        return True

    async def evaluate(
        self,
        requirement: InformationRequirement,
        record: ToolRecord,
        snapshot: ArtifactSnapshot,
    ) -> EvidenceEvaluation:
        second = record.exchange.action.call_id == "call-2"
        relation: Literal["supports", "partially_supports"] = (
            "supports" if second and self._complete_second else "partially_supports"
        )
        pointer = "/source_time" if second else "/value"
        missing = () if relation == "supports" else (("/value",) if second else ("/source_time",))
        return EvidenceEvaluation(
            relation=relation,
            pointers=(pointer,),
            missing_fields=missing,
            freshness="valid",
            scope_identity_sha256=(
                hashlib.sha256(b"shared-object").hexdigest() if self._shared_scope else None
            ),
            proof_strength="semantic",
        )


class _AttributedExtractor:
    key = "attributed"
    version = "1"

    def supports(self, requirement: InformationRequirement, record: ToolRecord) -> bool:
        del requirement, record
        return True

    async def evaluate(
        self,
        requirement: InformationRequirement,
        record: ToolRecord,
        snapshot: ArtifactSnapshot,
    ) -> EvidenceEvaluation:
        del requirement, snapshot
        key = str(record.exchange.action.arguments["key"])
        publisher = "publisher-a" if key in {"a", "a-again"} else "publisher-b"
        return EvidenceEvaluation(
            relation="supports",
            pointers=("/value",),
            freshness="valid",
            source_identity_sha256=hashlib.sha256(publisher.encode()).hexdigest(),
        )


class _SemanticExtractor:
    key = "semantic"
    version = "1"

    def __init__(
        self,
        *,
        result_kind: Literal["found", "empty", "not_found", "partial"] = "found",
        scope_completeness: Literal["complete", "partial", "unknown"] = "complete",
    ) -> None:
        self._result_kind: Literal["found", "empty", "not_found", "partial"] = result_kind
        self._scope_completeness: Literal["complete", "partial", "unknown"] = scope_completeness

    def supports(self, requirement: InformationRequirement, record: ToolRecord) -> bool:
        del requirement, record
        return True

    async def evaluate(
        self,
        requirement: InformationRequirement,
        record: ToolRecord,
        snapshot: ArtifactSnapshot,
    ) -> EvidenceEvaluation:
        del requirement, record, snapshot
        return EvidenceEvaluation(
            relation="supports",
            pointers=("/value",),
            freshness="valid",
            proof_strength="semantic",
            result_kind=self._result_kind,
            scope_completeness=self._scope_completeness,
        )


async def test_resolver_acquires_structural_material_without_claiming_need_satisfied() -> None:
    store, record = await _success_record()
    resolver = EvidenceResolver()

    ledger = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(_requirement(),),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )

    state = ledger.state_for("need-a")
    assert state.status is NeedStatus.ACQUIRED
    assert state.acquisition_complete
    assert not ledger.mandatory_satisfied((_requirement(),))
    assert len(ledger.bindings) == 1
    address = ledger.bindings[0].addresses[0]
    assert address.producer_call_id == "call-1"
    assert record.artifact is not None
    assert address.artifact_sha256 == record.artifact.sha256


async def test_one_semantic_fragment_does_not_upgrade_the_remaining_structural_material() -> None:
    class Mixed(_ProgressiveExtractor):
        async def evaluate(
            self,
            requirement: InformationRequirement,
            record: ToolRecord,
            snapshot: ArtifactSnapshot,
        ) -> EvidenceEvaluation:
            result = await super().evaluate(requirement, record, snapshot)
            return result.model_copy(
                update={
                    "proof_strength": (
                        "semantic" if record.exchange.action.call_id == "call-1" else "structural"
                    )
                }
            )

    store, records = await _success_records()
    requirement = _requirement(required_fields=("/value", "/source_time"))
    ledger = await EvidenceResolver((Mixed(complete_second=False, shared_scope=True),)).resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=records,
        read_artifact=lambda aid: store.get("run-1", aid),
    )
    assert ledger.states[0].status is NeedStatus.ACQUIRED
    assert not ledger.mandatory_satisfied((requirement,))


async def test_v4_judgment_keeps_its_digest_until_fresh_evidence_projection() -> None:
    store, record = await _success_record()
    resolver = EvidenceResolver()
    current = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(_requirement(),),
        records=(record,),
        read_artifact=lambda aid: store.get("run-1", aid),
    )
    # 模拟旧版本对结构字段的 satisfied 判断;读取历史不能偷偷改写既有 Frame 摘要。
    old_state = current.states[0].model_copy(
        update={"schema_version": 1, "status": NeedStatus.SATISFIED}
    )
    old = current.model_copy(update={"schema_version": 4, "states": (old_state,)})
    loaded = load_need_ledger(old.model_dump_json())
    assert loaded.progress_sha256() == old.progress_sha256()
    assert loaded.states[0].status is NeedStatus.SATISFIED
    projected = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(_requirement(),),
        records=(record,),
        previous=loaded,
        read_artifact=lambda aid: store.get("run-1", aid),
    )
    assert projected.states[0].status is NeedStatus.ACQUIRED
    assert projected.evidence_revision == loaded.evidence_revision + 1
    assert projected.progress_sha256() != loaded.progress_sha256()


async def test_profile_match_checks_normalized_parameters_and_semantic_proof() -> None:
    store, records = await _success_records()
    plan = EvidenceMatchPlan(
        plan_id="match-fetch-a",
        producer_name="fetch",
        producer_version="1",
        profile_version="fetch-evidence/1",
        surface_id="fetch.value",
        required_fields=("/value",),
        parameter_matches=(EvidenceParameterMatch(input_pointer="/key", allowed_values=("a",)),),
    )
    requirement = _requirement().model_copy(
        update={
            "evidence_match_plans": (plan,),
            "minimum_proof": "scoped_semantic",
        }
    )

    mismatched = await EvidenceResolver((_SemanticExtractor(),)).resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(records[1],),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    structural = await EvidenceResolver().resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(records[0],),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    semantic = await EvidenceResolver((_SemanticExtractor(),)).resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(records[0],),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )

    assert mismatched.bindings == ()
    assert mismatched.probes[0].reason_code == "evidence_scope_mismatch"
    assert structural.state_for(requirement.need_id).status is NeedStatus.PARTIAL
    assert structural.bindings[0].proof_strength == "scoped_structural"
    assert semantic.state_for(requirement.need_id).status is NeedStatus.SATISFIED
    assert semantic.bindings[0].proof_strength == "scoped_semantic"


@pytest.mark.parametrize(
    ("completion_mode", "scope_completeness", "expected"),
    [
        ("positive_value_required", "complete", NeedStatus.PARTIAL),
        ("report_findings", "complete", NeedStatus.SATISFIED),
        ("report_findings", "partial", NeedStatus.PARTIAL),
        ("exhaust_bounded_scope", "complete", NeedStatus.SATISFIED),
        ("exhaust_bounded_scope", "partial", NeedStatus.PARTIAL),
    ],
)
async def test_empty_result_requires_compatible_completion_mode_and_complete_scope(
    completion_mode: Literal["positive_value_required", "report_findings", "exhaust_bounded_scope"],
    scope_completeness: Literal["complete", "partial"],
    expected: NeedStatus,
) -> None:
    store, record = await _success_record()
    requirement = _requirement().model_copy(update={"completion_mode": completion_mode})

    ledger = await EvidenceResolver(
        (_SemanticExtractor(result_kind="empty", scope_completeness=scope_completeness),)
    ).resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )

    state = ledger.state_for(requirement.need_id)
    assert state.status is expected
    # 空列表的字段存在。正值要求缺结果, 报告空集或遍历全域要求缺范围证明。
    if expected is NeedStatus.PARTIAL:
        assert state.missing_fields == (
            "$result" if completion_mode == "positive_value_required" else "$scope",
        )
    else:
        assert state.missing_fields == ()


async def test_progress_digest_advances_for_new_attributed_source_not_duplicate_call() -> None:
    store = InMemoryArtifactStore()
    registry = ToolRegistry(
        (
            TypedTool(
                name="fetch",
                version="1",
                description="Fetch one value",
                input_type=_Input,
                output_type=_Output,
                execute=_fetch,
            ),
        )
    )
    executor = ToolExecutor("run-1", registry, store, ReadOnlyPolicy())
    records = tuple(
        [
            await executor.execute(
                ToolCallAction(
                    call_id=f"call-source-{index}",
                    tool_name="fetch",
                    arguments={"key": key},
                ),
                max_duration=1,
            )
            for index, key in enumerate(("a", "a-again", "b"), start=1)
        ]
    )
    resolver = EvidenceResolver((_AttributedExtractor(),))
    requirement = _requirement()
    first = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(records[0],),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    duplicate_source = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(records[1],),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
        previous=first,
    )
    independent_source = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(records[2],),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
        previous=duplicate_source,
    )

    assert duplicate_source.progress_sha256() == first.progress_sha256()
    assert independent_source.progress_sha256() != duplicate_source.progress_sha256()


@pytest.mark.parametrize("complete_second", [True, False])
@pytest.mark.parametrize("extra", [(), ("/unit",)])
async def test_resolver_does_not_join_fields_across_unrelated_action_scopes(
    complete_second: bool,
    extra: tuple[str, ...],
) -> None:
    store, records = await _success_records()
    requirement = _requirement(required_fields=("/value", "/source_time", *extra))

    ledger = await EvidenceResolver(
        (_ProgressiveExtractor(complete_second=complete_second),)
    ).resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=records,
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )

    state = ledger.state_for(requirement.need_id)
    assert state.status is NeedStatus.PARTIAL
    # /unit 从未出现时, 跨范围合并也补不齐字段, 不能把缺值误报为关联缺失。
    assert state.missing_fields == ("/source_time", *(extra or ("$scope",)))
    assert len(state.evidence_binding_ids) == 2


async def test_resolver_joins_fields_only_with_adapter_declared_scope_identity() -> None:
    store, records = await _success_records()
    requirement = _requirement(required_fields=("/value", "/source_time"))

    ledger = await EvidenceResolver(
        (_ProgressiveExtractor(complete_second=False, shared_scope=True),)
    ).resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=records,
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )

    state = ledger.state_for(requirement.need_id)
    assert state.status is NeedStatus.SATISFIED
    assert state.missing_fields == ()


async def test_profile_surfaces_require_one_shared_scope_before_cross_plan_join() -> None:
    store, records = await _success_records()
    plans = tuple(
        EvidenceMatchPlan(
            plan_id=f"match-{key}",
            producer_name="fetch",
            producer_version="1",
            profile_version="fetch-evidence/1",
            surface_id=f"fetch.{key}",
            required_fields=(pointer,),
            parameter_matches=(
                EvidenceParameterMatch(input_pointer="/key", allowed_values=(key,)),
            ),
        )
        for key, pointer in (("a", "/value"), ("b", "/source_time"))
    )
    requirement = _requirement(required_fields=("/value", "/source_time")).model_copy(
        update={"evidence_match_plans": plans, "minimum_proof": "scoped_semantic"}
    )

    unrelated = await EvidenceResolver((_ProgressiveExtractor(complete_second=False),)).resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=records,
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    joined = await EvidenceResolver(
        (_ProgressiveExtractor(complete_second=False, shared_scope=True),)
    ).resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=records,
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )

    assert unrelated.state_for(requirement.need_id).status is NeedStatus.PARTIAL
    assert unrelated.state_for(requirement.need_id).missing_fields == ("$scope",)
    assert joined.state_for(requirement.need_id).status is NeedStatus.SATISFIED


async def test_complete_profile_plans_are_alternative_producers_across_scopes() -> None:
    store, records = await _success_records()
    plans = tuple(
        EvidenceMatchPlan(
            plan_id=f"match-{key}",
            producer_name="fetch",
            producer_version="1",
            profile_version="fetch-evidence/1",
            surface_id=f"fetch.{key}",
            required_fields=("/value",),
            parameter_matches=(
                EvidenceParameterMatch(input_pointer="/key", allowed_values=(key,)),
            ),
        )
        for key in ("a", "b")
    )
    requirement = _requirement(required_fields=("/value",)).model_copy(
        update={"evidence_match_plans": plans, "minimum_proof": "scoped_semantic"}
    )

    ledger = await EvidenceResolver((_ProgressiveExtractor(complete_second=False),)).resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=records,
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )

    assert ledger.state_for(requirement.need_id).status is NeedStatus.SATISFIED
    assert ledger.state_for(requirement.need_id).missing_fields == ()


async def test_resolver_preserves_partial_fields_and_retryable_failures() -> None:
    store, record = await _success_record()
    partial = await EvidenceResolver().resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(_requirement(required_fields=("/value", "/missing")),),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    assert partial.state_for("need-a").status is NeedStatus.PARTIAL
    assert partial.state_for("need-a").missing_fields == ("/missing",)

    failure = ToolRecord(
        exchange=ToolExchange(
            action=ToolCallAction(call_id="call-2", tool_name="fetch", arguments={"key": "b"}),
            observation=ToolFailedObservation(
                call_id="call-2",
                tool_name="fetch",
                error=RunError(
                    category=ErrorCategory.TOOL_FAILURE,
                    message="temporary source failure",
                    retryable=True,
                ),
            ),
        )
    )
    unavailable = await EvidenceResolver().resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(_requirement(),),
        records=(failure,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    failed = unavailable.state_for("need-a")
    assert failed.status is NeedStatus.UNAVAILABLE
    assert failed.can_retry and failed.failures[0].retryable


async def test_zero_field_match_is_preserved_as_schema_mismatch_probe() -> None:
    store, record = await _success_record()
    resolver = EvidenceResolver()
    requirement = _requirement(required_fields=("/missing",))

    first = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    repeated = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
        previous=first,
    )

    assert first.bindings == ()
    assert first.state_for("need-a").status is NeedStatus.PENDING
    assert len(first.probes) == 1
    assert first.probes[0].status == "schema_mismatch"
    assert first.probes[0].missing_fields == ("/missing",)
    assert repeated.evidence_revision == first.evidence_revision
    assert repeated.progress_sha256() == first.progress_sha256()


def test_v1_need_ledger_is_explicitly_upcast_without_inventing_probes() -> None:
    legacy: dict[str, object] = {
        "schema_version": 1,
        "work_id": "work-a",
        "task_revision": 1,
        "frame_revision": 1,
        "evidence_revision": 1,
        "states": [
            {
                "schema_version": 1,
                "need_id": "need-a",
                "status": "pending",
                "evidence_binding_ids": [],
                "missing_fields": [],
                "failures": [],
                "can_retry": False,
            }
        ],
        "bindings": [],
    }

    ledger = load_need_ledger(legacy)

    assert ledger.schema_version == 5
    assert ledger.probes == ()
    legacy_progress: list[dict[str, object]] = [
        {
            "need_id": "need-a",
            "status": "pending",
            "missing_fields": (),
            "can_retry": False,
            "failures": [],
            "evidence": [],
        }
    ]
    assert (
        ledger.progress_sha256()
        == hashlib.sha256(
            json.dumps(legacy_progress, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )


async def test_resolver_keeps_acquired_prior_material_when_a_later_attempt_fails() -> None:
    store, record = await _success_record()
    resolver = EvidenceResolver()
    first = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(_requirement(),),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    failure = ToolRecord(
        exchange=ToolExchange(
            action=ToolCallAction(call_id="call-later", tool_name="fetch", arguments={"key": "a"}),
            observation=ToolFailedObservation(
                call_id="call-later",
                tool_name="fetch",
                error=RunError(
                    category=ErrorCategory.TOOL_FAILURE,
                    message="later source failure",
                    retryable=True,
                ),
            ),
        )
    )

    merged = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(_requirement(),),
        records=(failure,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
        previous=first,
    )

    state = merged.state_for("need-a")
    assert state.status is NeedStatus.ACQUIRED
    assert state.evidence_binding_ids == first.state_for("need-a").evidence_binding_ids
    assert state.failures == ()


async def test_current_data_is_not_claimed_fresh_by_structural_coverage() -> None:
    store, record = await _success_record()
    ledger = await EvidenceResolver().resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(_requirement(freshness="current"),),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    assert ledger.state_for("need-a").status is NeedStatus.PARTIAL
    assert "$freshness" in ledger.state_for("need-a").missing_fields


@pytest.mark.parametrize("value_freshness", ["unknown", "valid"])
async def test_current_requirement_needs_fresh_evidence_for_each_field(
    value_freshness: Literal["unknown", "valid"],
) -> None:
    class TimedFragments(_ProgressiveExtractor):
        async def evaluate(
            self,
            requirement: InformationRequirement,
            record: ToolRecord,
            snapshot: ArtifactSnapshot,
        ) -> EvidenceEvaluation:
            fragment = await super().evaluate(requirement, record, snapshot)
            if fragment.pointers == ("/value",):
                return fragment.model_copy(update={"freshness": value_freshness})
            return fragment

    # 两次调用属于同一对象。时间字段来自新鲜来源。另一次调用提供的值仍须独立满足时效。
    store, records = await _success_records()
    requirement = _requirement(required_fields=("/value", "/source_time"), freshness="current")
    resolver = EvidenceResolver((TimedFragments(complete_second=False, shared_scope=True),))
    ledger = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=records,
        read_artifact=lambda aid: store.get("run-1", aid),
    )
    state = ledger.state_for(requirement.need_id)
    complete = value_freshness == "valid"
    assert state.status is (NeedStatus.SATISFIED if complete else NeedStatus.PARTIAL)
    assert state.missing_fields == (() if complete else ("$freshness",))
    assert requirement.covered_by(ledger.bindings) == complete


async def test_progress_digest_advances_for_a_new_structural_query_scope() -> None:
    store, records = await _success_records()
    resolver = EvidenceResolver()
    requirement = _requirement(freshness="current")
    first = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(records[0],),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    duplicate_partial = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=2,
        requirements=(requirement,),
        records=(records[1],),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
        previous=first,
    )

    assert duplicate_partial.evidence_revision == first.evidence_revision + 1
    assert len(duplicate_partial.bindings) == 2
    assert duplicate_partial.progress_sha256() != first.progress_sha256()


async def test_domain_extractor_can_report_contradiction_without_changing_core_rules() -> None:
    class ContradictionExtractor:
        key = "domain-check"
        version = "1"

        def supports(self, requirement: InformationRequirement, record: ToolRecord) -> bool:
            return True

        async def evaluate(
            self,
            requirement: InformationRequirement,
            record: ToolRecord,
            snapshot: ArtifactSnapshot,
        ) -> EvidenceEvaluation:
            return EvidenceEvaluation(
                relation="contradicts",
                pointers=("/value",),
                freshness="valid",
            )

    store, record = await _success_record()
    ledger = await EvidenceResolver((ContradictionExtractor(),)).resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(_requirement(),),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    assert ledger.state_for("need-a").status is NeedStatus.CONTRADICTED


async def test_ledger_revision_changes_only_when_projected_semantics_change() -> None:
    store, record = await _success_record()
    resolver = EvidenceResolver()
    first = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(_requirement(),),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    unchanged = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(_requirement(),),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
        previous=first,
    )
    changed = await resolver.resolve(
        work_id="work-a",
        task_revision=2,
        frame_revision=2,
        requirements=(_requirement(),),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
        previous=unchanged,
    )
    assert unchanged.evidence_revision == first.evidence_revision
    assert changed.evidence_revision == first.evidence_revision + 1


async def test_requirement_dependency_graph_rejects_cycles_before_evidence_projection() -> None:
    resolver = EvidenceResolver()
    requirements = (
        _requirement(need_id="need-a", depends_on=("need-b",)),
        _requirement(need_id="need-b", depends_on=("need-a",)),
    )

    with pytest.raises(ValueError, match="acyclic"):
        await resolver.resolve(
            work_id="work-a",
            task_revision=1,
            frame_revision=1,
            requirements=requirements,
            records=(),
            read_artifact=lambda artifact_id: pytest.fail(artifact_id),
        )


def _profiled_requirement(keys: tuple[str, ...] = ("a", "b")) -> InformationRequirement:
    return _requirement().model_copy(
        update={
            "minimum_proof": "scoped_semantic",
            "evidence_match_plans": tuple(
                EvidenceMatchPlan(
                    plan_id=f"plan-{key}",
                    producer_name="fetch",
                    producer_version="1",
                    profile_version="fetch/1",
                    surface_id="fetch.value",
                    required_fields=("/value",),
                    parameter_matches=(
                        EvidenceParameterMatch(input_pointer="/key", allowed_values=(key,)),
                    ),
                )
                for key in keys
            ),
        }
    )


async def _failed_record(key: str, call_id: str, *, retryable: bool = False) -> ToolRecord:
    async def fail(arguments: _Input, context: ToolContext) -> _Output:
        raise ToolFault(ErrorCategory.TOOL_FAILURE, "source unavailable", retryable=retryable)

    tool = TypedTool(
        name="fetch",
        version="1",
        description="Fetch one value",
        input_type=_Input,
        output_type=_Output,
        execute=fail,
    )
    return await ToolExecutor(
        "run-1", ToolRegistry((tool,)), InMemoryArtifactStore(), ReadOnlyPolicy()
    ).execute(
        ToolCallAction(call_id=call_id, tool_name="fetch", arguments={"key": key}), max_duration=1
    )


@pytest.mark.parametrize("failed", [False, True])
async def test_non_applicable_records_are_audit_only_and_never_read_artifacts(failed: bool) -> None:
    _, records = await _success_records()
    record = await _failed_record("b", "failed-b") if failed else records[1]
    requirement = _profiled_requirement(("a",))
    resolver = EvidenceResolver()

    async def unexpected_read(artifact_id: str) -> ArtifactSnapshot:
        raise AssertionError("unrelated artifacts must not be read")

    empty = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(),
        read_artifact=unexpected_read,
    )
    ledger = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(record,),
        read_artifact=unexpected_read,
        previous=empty,
    )

    state = ledger.state_for(requirement.need_id)
    assert state.status is NeedStatus.PENDING
    assert state.failures == () and state.acquisition_status == "open"
    assert ledger.bindings == ()
    assert ledger.probes[0].status == "not_applicable"
    assert ledger.progress_sha256() == empty.progress_sha256()


async def test_failure_attribution_survives_incremental_projection_without_double_counting() -> (
    None
):
    failure = await _failed_record("a", "failed-a", retryable=True)
    requirement = _profiled_requirement()
    resolver = EvidenceResolver()
    store = InMemoryArtifactStore()
    first = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(failure,),
        read_artifact=lambda identity: store.get("run-1", identity),
    )
    restored = load_need_ledger(first.model_dump_json())
    repeated = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(failure,),
        read_artifact=lambda identity: store.get("run-1", identity),
        previous=restored,
    )
    second_failure = await _failed_record("a", "failed-a-2", retryable=True)
    exhausted_a = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(second_failure,),
        read_artifact=lambda identity: store.get("run-1", identity),
        previous=repeated,
    )

    assert repeated.evidence_revision == first.evidence_revision
    state = repeated.state_for(requirement.need_id)
    assert len(state.failures) == 1 and state.can_retry
    assert state.failures[0].match_plan_id == "plan-a"
    assert state.failures[0].attempt_identity_sha256 is not None
    # A's retry bound is consumed, but untried B is still open.
    assert exhausted_a.state_for(requirement.need_id).status is NeedStatus.PENDING
    assert exhausted_a.state_for(requirement.need_id).acquisition_status == "open"
    assert not exhausted_a.state_for(requirement.need_id).can_retry


async def test_alternative_success_satisfies_need_after_another_producer_failed() -> None:
    store, records = await _success_records()
    failure = await _failed_record("b", "failed-b")
    requirement = _profiled_requirement()
    resolver = EvidenceResolver((_SemanticExtractor(),))
    first = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(failure,),
        read_artifact=lambda identity: store.get("run-1", identity),
    )
    completed = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(records[0],),
        read_artifact=lambda identity: store.get("run-1", identity),
        previous=load_need_ledger(first.model_dump_json()),
    )

    assert completed.state_for(requirement.need_id).status is NeedStatus.SATISFIED
    assert completed.state_for(requirement.need_id).failures == ()


async def test_unattributed_or_denied_failure_cannot_claim_a_profile_path() -> None:
    failure = await _failed_record("a", "failed-a")
    assert failure.authorization is not None
    variants = (
        failure.model_copy(update={"authorization": None}),
        failure.model_copy(
            update={"authorization": failure.authorization.model_copy(update={"allowed": False})}
        ),
    )
    for record in variants:
        ledger = await EvidenceResolver().resolve(
            work_id="work-a",
            task_revision=1,
            frame_revision=1,
            requirements=(_profiled_requirement(("a",)),),
            records=(record,),
            read_artifact=lambda identity: InMemoryArtifactStore().get("run-1", identity),
        )
        assert ledger.states[0].status is NeedStatus.PENDING
        assert ledger.states[0].failures == ()


async def test_resolver_cancellation_closes_in_flight_artifact_read() -> None:
    _, record = await _success_record()
    started, closed = asyncio.Event(), asyncio.Event()

    async def read(artifact_id: str) -> ArtifactSnapshot:
        started.set()
        try:
            await asyncio.Event().wait()
            raise AssertionError("cancelled read resumed")
        finally:
            closed.set()

    owner = asyncio.create_task(
        EvidenceResolver().resolve(
            work_id="work-a",
            task_revision=1,
            frame_revision=1,
            requirements=(_requirement(),),
            records=(record,),
            read_artifact=read,
        )
    )
    await asyncio.wait_for(started.wait(), 1)
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    assert closed.is_set()


async def test_v3_failure_migration_keeps_unknown_attribution_and_reprojects_conservatively() -> (
    None
):
    failure = await _failed_record("b", "failed-b")
    store = InMemoryArtifactStore()
    legacy = (
        await EvidenceResolver().resolve(
            work_id="work-a",
            task_revision=1,
            frame_revision=1,
            requirements=(_requirement(),),
            records=(failure,),
            read_artifact=lambda identity: store.get("run-1", identity),
        )
    ).model_dump(mode="json")
    legacy["schema_version"] = 3
    for state in legacy["states"]:
        state.pop("acquisition_status")
        for item in state["failures"]:
            item.pop("match_plan_id")
            item.pop("attempt_identity_sha256")
    for probe in legacy["probes"]:
        probe.pop("attempt_identity_sha256")
    restored = load_need_ledger(legacy)
    assert restored.states[0].status is NeedStatus.UNAVAILABLE
    assert restored.states[0].acquisition_status == "open"
    assert restored.states[0].failures[0].match_plan_id is None
    reprojected = await EvidenceResolver().resolve(
        work_id="work-a",
        task_revision=2,
        frame_revision=2,
        requirements=(_profiled_requirement(("a",)),),
        records=(),
        read_artifact=lambda identity: store.get("run-1", identity),
        previous=restored,
    )
    assert reprojected.states[0].status is NeedStatus.PENDING
    assert reprojected.states[0].failures == ()


async def test_new_failed_query_does_not_masquerade_as_semantic_progress() -> None:
    requirement = _profiled_requirement(("a",))
    plan = requirement.evidence_match_plans[0].model_copy(
        update={
            "parameter_matches": (
                EvidenceParameterMatch(input_pointer="/key", allowed_values=("a", "b")),
            ),
        }
    )
    requirement = requirement.model_copy(update={"evidence_match_plans": (plan,)})
    resolver = EvidenceResolver()
    store = InMemoryArtifactStore()
    first = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(await _failed_record("a", "failure-a", retryable=True),),
        read_artifact=lambda identity: store.get("run-1", identity),
    )
    second = await resolver.resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(requirement,),
        records=(await _failed_record("b", "failure-b", retryable=True),),
        read_artifact=lambda identity: store.get("run-1", identity),
        previous=first,
    )

    assert second.states[0].can_retry
    assert second.evidence_revision > first.evidence_revision
    assert second.progress_sha256() == first.progress_sha256()


async def test_continuation_reconciles_accepted_addresses_and_invalidates_changed_needs() -> None:
    store, record = await _success_record()
    prior = _requirement()
    ledger = await EvidenceResolver().resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(prior,),
        records=(record,),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    assert record.artifact is not None
    snapshot = await store.get("run-1", record.artifact.artifact_id)
    sources = {record.artifact.artifact_id: snapshot}
    result = reconcile_evidence(prior, prior, ledger, sources)
    assert result.status == "reusable"
    assert result.addresses == ledger.bindings[0].addresses

    assert reconcile_evidence(prior, prior, ledger, {}).reason == "source_unavailable"
    changed = _requirement(required_fields=("/source_time",))
    assert reconcile_evidence(changed, prior, ledger, sources).reason == "requirement_changed"

    current = _requirement(freshness="current")
    assert reconcile_evidence(current, current, ledger, sources).status == "recheck"
    stale = ledger.model_copy(
        update={"bindings": (ledger.bindings[0].model_copy(update={"freshness": "stale"}),)}
    )
    assert reconcile_evidence(prior, prior, stale, sources).reason == "stale_binding"
    empty = await EvidenceResolver().resolve(
        work_id="work-a",
        task_revision=1,
        frame_revision=1,
        requirements=(prior,),
        records=(),
        read_artifact=lambda artifact_id: store.get("run-1", artifact_id),
    )
    assert reconcile_evidence(prior, prior, empty, sources).status == "missing"
