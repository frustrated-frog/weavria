import asyncio
from dataclasses import replace

import pytest
from pydantic import BaseModel, Field

from weavria.artifacts import ArtifactSnapshot, InMemoryArtifactStore
from weavria.context import ControlContextBuilder, ControlEvidencePlan, EvidenceContextBuilder
from weavria.core import (
    CallSkipped,
    CompletionAccept,
    CompletionChecked,
    CompletionDecision,
    CompletionRepair,
    ControlEvent,
    ControlFeedback,
    ControlRequest,
    ErrorCategory,
    EvidenceDeliveryManifest,
    FinalizationStarted,
    FinishAction,
    ModelResponse,
    ModelTurn,
    RecoveryRange,
    RunEnded,
    RunStatus,
    TaskDirective,
    TaskInput,
    TaskObservation,
    ToolBatch,
    ToolCallAction,
    ToolFailedObservation,
    ToolRecord,
    ToolStarted,
    TurnFeedback,
    minimum_exchange,
)
from weavria.harness import (
    CapabilityNeed,
    CompletionCriterion,
    EvidenceEvaluation,
    EvidenceResolver,
    InformationNeed,
    InformationRequirement,
    ModelTaskInterpreter,
    NeedFinalizationPolicy,
    StructuralEvidenceExtractor,
    TaskObligationCompletionPolicy,
    TaskSpecification,
    TaskUnderstandingEngine,
)
from weavria.models import FakeControlProvider, FakeModelProvider
from weavria.runtime import (
    AgentLoop,
    Clock,
    CompletionContext,
    CompletionPolicy,
    EventAcceptanceError,
    FinalizationAssessment,
    FinalizationPolicy,
    LayeredCompletionPolicy,
    RunJournal,
    RunLimits,
    SystemClock,
    ToolScheduling,
    TurnPreparation,
    TurnPreparer,
    reduce_event,
)
from weavria.tools import ToolContext, ToolRegistry, TypedTool


class Input(BaseModel):
    key: str


class Output(BaseModel):
    value: str
    details: dict[str, str] = Field(default_factory=dict)


class RecordEvidence(StructuralEvidenceExtractor):
    """在测试领域明确 /value 是指定 key 的答案,以验证语义就绪后的 synthesis。"""

    key = "test-record-value"

    async def evaluate(
        self, requirement: InformationRequirement, record: ToolRecord, snapshot: ArtifactSnapshot
    ) -> EvidenceEvaluation:
        result = await super().evaluate(requirement, record, snapshot)
        assert isinstance(snapshot.value, dict)
        assert snapshot.value["value"] == record.exchange.action.arguments["key"]
        return result.model_copy(update={"proof_strength": "semantic"})


async def setup(
    turns: tuple[ModelTurn, ...],
    *,
    fields: tuple[str, ...] = ("/value",),
    max_calls: int = 5,
    reserve: int = 2,
    completion: CompletionPolicy | None = None,
    limits: RunLimits | None = None,
    provider: FakeControlProvider | None = None,
    store: InMemoryArtifactStore | None = None,
    required_action: bool = False,
    context_builder: ControlContextBuilder | None = None,
    preparation: TurnPreparer | None = None,
    finalization: FinalizationPolicy | None = None,
    tools: ToolRegistry | None = None,
    scheduling: ToolScheduling | None = None,
    clock: Clock | None = None,
    journal: RunJournal | None = None,
) -> tuple[AgentLoop, FakeControlProvider]:
    async def read(arguments: Input, context: ToolContext) -> Output:
        return Output(value=arguments.key)

    names = ("read", "deliver") if required_action else ("read",)
    tools = tools or ToolRegistry(
        tuple(
            TypedTool(
                name=name,
                version="1",
                description="Produce a result",
                input_type=Input,
                output_type=Output,
                execute=read,
            )
            for name in names
        )
    )
    task = TaskInput(goal="Read the requested record")
    spec = TaskSpecification(
        route="execute",
        intent="Read",
        goal=task.goal,
        information_needs=(
            InformationNeed(
                description="Record",
                source="external",
                required_fields=fields,
                capability_names=("read",),
            ),
        ),
        capability_needs=tuple(
            CapabilityNeed(name=name, purpose="Produce result", necessity="required")
            for name in names
        ),
        completion_criteria=(
            CompletionCriterion(kind="capability_result", description="Read", capability="read"),
            *(
                (
                    CompletionCriterion(
                        kind="capability_result", description="Deliver", capability="deliver"
                    ),
                )
                if required_action
                else ()
            ),
            CompletionCriterion(kind="response", description="Answer"),
        ),
    )
    prepared = await TaskUnderstandingEngine(
        ModelTaskInterpreter(
            FakeModelProvider(
                (
                    ModelResponse(
                        action=ToolCallAction(
                            call_id="spec",
                            tool_name="declare_task_specification",
                            arguments=spec.model_dump(mode="json"),
                        )
                    ),
                )
            )
        )
    ).prepare(input_id="input", task=task, history=(), tools=tools)
    provider = provider or FakeControlProvider(turns)
    agent = AgentLoop(
        run_id="run",
        task=task,
        instructions="Answer accurately",
        model=provider,
        tools=tools,
        artifacts=store or InMemoryArtifactStore(),
        task_observation=prepared.observation,
        limits=limits
        or RunLimits(
            max_model_calls=max_calls, max_request_bytes=24_000, finalization_model_calls=reserve
        ),
        completion=completion or TaskObligationCompletionPolicy(),
        finalization=finalization or NeedFinalizationPolicy(EvidenceResolver((RecordEvidence(),))),
        context_builder=context_builder,
        preparation=preparation,
        scheduling=scheduling,
        clock=clock,
        journal=journal,
    )
    return agent, provider


def read(call_id: str = "read-1") -> ModelTurn:
    return ModelTurn(
        decision=ToolBatch(
            calls=(ToolCallAction(call_id=call_id, tool_name="read", arguments={"key": "A"}),)
        )
    )


def finish(text: str = "The requested value is A") -> ModelTurn:
    return ModelTurn(decision=FinishAction(output=text))


async def test_ready_evidence_enters_synthesis_and_replays() -> None:
    agent, provider = await setup((read(), finish()))
    result = await agent.execute()
    assert result.status is RunStatus.COMPLETED
    starts = [event.data for event in agent.events if isinstance(event.data, FinalizationStarted)]
    assert len(starts) == 1 and starts[0].mode == "complete"
    assert "FINALIZATION" in provider.requests[-1].instructions
    assert "Available tools:" not in provider.requests[-1].instructions
    replayed = None
    for event in agent.events:
        replayed = reduce_event(replayed, event)
    assert replayed is not None and replayed.result is not None
    assert replayed.result.output == result.output and replayed.result.status is result.status


async def test_tools_are_rejected_in_synthesis_without_dispatch() -> None:
    agent, _ = await setup((read(), read("forbidden")))
    result = await agent.execute()
    assert result.status is RunStatus.FAILED
    assert agent.state.tool_calls == 1
    assert (
        result.error is not None and result.error.category is ErrorCategory.INVALID_MODEL_RESPONSE
    )


async def test_reserve_allows_limited_answer_without_claiming_task_verified() -> None:
    agent, _ = await setup(
        (read(), finish("Only value is available; the additional field is unverified")),
        fields=("/value", "/details/extra"),
        max_calls=3,
    )
    result = await agent.execute()
    assert result.status is RunStatus.COMPLETED
    assert agent.state.finalization is not None and agent.state.finalization.mode == "limited"
    assert agent.state.assessment is not None
    assert agent.state.assessment.decision.kind == "unverifiable"
    assert agent.state.assessment.decision.reason == "finalization_incomplete_evidence"


async def test_early_readiness_cannot_force_a_limited_delivery_view() -> None:
    class Misleading(NeedFinalizationPolicy):
        version = "misleading/1"

        async def assess(
            self,
            context: CompletionContext,
            *,
            request: ControlRequest | None,
            manifest: EvidenceDeliveryManifest | None,
        ) -> FinalizationAssessment:
            assessed = await super().assess(context, request=request, manifest=manifest)
            if assessed.eligible:
                # 故意模拟“仍有缺口却宣称提前就绪”的策略;宿主必须以确切交付为准。
                return replace(
                    assessed,
                    mode="limited" if request is not None else assessed.mode,
                    missing_need_ids=("not-delivered",),
                )
            return assessed

    agent, provider = await setup((read(), finish()), finalization=Misleading())
    result = await agent.execute()
    assert result.status is RunStatus.COMPLETED
    assert agent.state.finalization is None
    assert "FINALIZATION" not in provider.requests[-1].instructions


async def test_tool_budget_still_allows_limited_synthesis_of_successful_evidence() -> None:
    agent, _ = await setup(
        (read(), finish("Only value is known; the additional field is unavailable")),
        fields=("/value", "/details/extra"),
        limits=RunLimits(
            max_model_calls=5,
            max_tool_calls=1,
            max_request_bytes=24_000,
            finalization_model_calls=2,
        ),
    )
    result = await agent.execute()
    assert result.status is RunStatus.COMPLETED and result.task_outcome == "unverifiable"
    assert agent.state.finalization is not None
    assert agent.state.finalization.mode == "limited"
    assert agent.state.finalization.reason == "tool_budget"
    assert agent.state.finalization.evidence_call_ids == ("read-1",)
    assert agent.state.finalization.missing_need_ids


async def test_no_evidence_at_reserve_does_not_fabricate_an_answer() -> None:
    agent, _ = await setup((finish("premature"), finish("should not be called")), max_calls=3)
    result = await agent.execute()
    assert result.status is RunStatus.BUDGET_EXHAUSTED
    assert result.output is None and agent.state.model_calls == 1
    ended = agent.events[-1].data
    assert isinstance(ended, RunEnded) and ended.reason == "finalization_evidence_unavailable"


async def test_publication_repair_is_not_bypassed_in_synthesis() -> None:
    class Reject:
        version = "reject/1"

        async def verify(self, context: CompletionContext) -> CompletionRepair:
            return CompletionRepair(
                issue_codes=("fact_conflict",), guidance="Correct the conflicting claim"
            )

    agent, _ = await setup(
        (read(), finish("bad"), finish("bad")),
        completion=LayeredCompletionPolicy(TaskObligationCompletionPolicy(), Reject()),
    )
    result = await agent.execute()
    assert result.status is RunStatus.FAILED
    assert result.output is None
    assert result.error is not None
    assert "fact_conflict" in result.error.message
    assert any(isinstance(event.data, CompletionChecked) for event in agent.events)


@pytest.mark.parametrize("reserve", [-1, True, 3])
def test_reserve_configuration_is_bounded(reserve: int) -> None:
    with pytest.raises(ValueError):
        RunLimits(max_model_calls=3, finalization_model_calls=reserve)


async def test_cancel_during_final_model_cleans_up_and_never_publishes() -> None:
    started, closed = asyncio.Event(), asyncio.Event()

    class Gated(FakeControlProvider):
        attempts = 0

        async def generate_turn(self, request: ControlRequest) -> ModelTurn:
            self.attempts += 1
            if self.attempts == 2:
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()
            return await super().generate_turn(request)

    agent, _ = await setup((), provider=Gated((read(), finish())))
    owner = asyncio.create_task(agent.execute())
    await asyncio.wait_for(started.wait(), 1)
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    assert closed.is_set()
    assert agent.state.result is not None and agent.state.result.status is RunStatus.CANCELLED
    assert agent.state.result.output is None


async def test_steering_discards_old_finalization_and_old_candidate() -> None:
    started, release = asyncio.Event(), asyncio.Event()

    class Gated(FakeControlProvider):
        attempts = 0

        async def generate_turn(self, request: ControlRequest) -> ModelTurn:
            self.attempts += 1
            if self.attempts == 2:
                started.set()
                await release.wait()
            return await super().generate_turn(request)

    agent, provider = await setup(
        (), provider=Gated((read(), finish("obsolete"), finish("revised answer")))
    )
    owner = asyncio.create_task(agent.execute())
    await asyncio.wait_for(started.wait(), 1)
    await agent.apply_directive(TaskDirective(input_id="update", text="Use the revised goal"))
    release.set()
    result = await owner
    assert result.status is RunStatus.COMPLETED and result.output == "revised answer"
    assert agent.state.finalization is None and agent.state.task.revision == 2
    assert provider.requests[-1].task.revision == 2


async def test_exploration_timeout_preserves_parent_budget_for_synthesis() -> None:
    closed = asyncio.Event()

    class SlowSecond(FakeControlProvider):
        attempts = 0

        async def generate_turn(self, request: ControlRequest) -> ModelTurn:
            self.attempts += 1
            if self.attempts == 2:
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()
            return await super().generate_turn(request)

    limits = RunLimits(
        max_model_calls=5,
        max_request_bytes=24_000,
        max_duration=0.5,
        max_model_duration=1,
        max_completion_duration=0.08,
        finalization_model_calls=1,
        finalization_seconds=0.25,
    )
    baseline, _ = await setup(
        (),
        fields=("/value", "/details/extra"),
        provider=SlowSecond((read(), finish("Only the value is established"))),
        limits=replace(limits, finalization_model_calls=0),
    )
    baseline_result = await baseline.execute()
    assert baseline_result.status is RunStatus.BUDGET_EXHAUSTED
    assert baseline_result.output is None
    closed.clear()
    agent, _ = await setup(
        (),
        fields=("/value", "/details/extra"),
        provider=SlowSecond((read(), finish("Only the value is established"))),
        limits=limits,
    )
    result = await agent.execute()
    assert closed.is_set()
    assert result.status is RunStatus.COMPLETED and agent.state.model_calls == 3
    assert agent.state.finalization is not None and agent.state.finalization.mode == "limited"


async def test_reference_receipt_is_not_delivered_evidence() -> None:
    store = InMemoryArtifactStore()
    agent, provider = await setup((read(), finish()), store=store)
    await agent.execute()
    record = agent.state.records[0]
    context = CompletionContext(
        "run",
        agent.state.task,
        FinishAction(output="candidate"),
        agent.state.records,
        store,
        provider.requests[0].task_observation,
    )
    reference_only = ControlRequest(
        instructions="Finish", task=agent.state.task, history=(minimum_exchange(record),)
    )
    assessed = await NeedFinalizationPolicy().assess(context, request=reference_only, manifest=None)
    context.close()
    assert assessed.mode == "unavailable"


async def test_synthesis_cannot_replace_an_unfinished_required_action() -> None:
    agent, _ = await setup((read(), finish("premature"), finish("premature")), required_action=True)
    result = await agent.execute()
    assert result.status is RunStatus.FAILED and result.output is None
    assert agent.state.finalization is None
    assert not any(isinstance(event.data, FinalizationStarted) for event in agent.events)


async def test_stalled_information_repair_can_use_reserved_synthesis() -> None:
    turns = (
        read(),
        finish("premature"),
        finish("still missing"),
        finish("Only value is established"),
    )
    baseline, _ = await setup(turns, fields=("/value", "/details/extra"), max_calls=8, reserve=0)
    baseline_result = await baseline.execute()
    assert baseline_result.status is RunStatus.FAILED and baseline_result.output is None
    agent, provider = await setup(
        turns, fields=("/value", "/details/extra"), max_calls=8, reserve=1
    )
    result = await agent.execute()
    assert result.status is RunStatus.COMPLETED and result.task_outcome == "unverifiable"
    assert result.output == "Only value is established"
    assert agent.state.model_calls == 4 and agent.state.tool_calls == 1
    assert agent.state.finalization is not None and agent.state.finalization.mode == "limited"
    assert "FINALIZATION" in provider.requests[-1].instructions


async def test_stalled_repair_synthesis_still_enforces_publication_veto() -> None:
    class Reject:
        version = "reject/1"

        async def verify(self, context: CompletionContext) -> CompletionRepair:
            return CompletionRepair(issue_codes=("fact_conflict",), guidance="Correct the claim")

    agent, _ = await setup(
        (read(), finish(), finish(), finish(), finish()),
        fields=("/value", "/details/extra"),
        max_calls=8,
        reserve=1,
        completion=LayeredCompletionPolicy(TaskObligationCompletionPolicy(), Reject()),
    )
    result = await agent.execute()
    assert agent.state.finalization is not None
    assert result.status is not RunStatus.COMPLETED and result.output is None


async def test_stalled_repair_cannot_skip_an_independent_required_action() -> None:
    agent, _ = await setup(
        (read(), finish(), finish()),
        fields=("/value", "/details/extra"),
        max_calls=8,
        reserve=1,
        required_action=True,
    )
    result = await agent.execute()
    assert result.status is RunStatus.FAILED and result.output is None
    assert agent.state.finalization is None


async def test_context_preparation_cannot_spend_the_synthesis_reserve() -> None:
    closed = asyncio.Event()
    store = InMemoryArtifactStore()

    class SlowExploration(EvidenceContextBuilder):
        async def build_control(
            self,
            *,
            run_id: str,
            instructions: str,
            task: TaskInput,
            task_observation: TaskObservation | None = None,
            records: tuple[ToolRecord, ...],
            max_request_bytes: int,
            feedback: TurnFeedback | None = None,
            control: ControlFeedback | None = None,
            required_call_ids: tuple[str, ...] = (),
            feedback_reserve_floor_bytes: int = 0,
        ) -> ControlEvidencePlan:
            if records and "FINALIZATION" not in instructions:
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()
            return await super().build_control(
                run_id=run_id,
                instructions=instructions,
                task=task,
                task_observation=task_observation,
                records=records,
                max_request_bytes=max_request_bytes,
                feedback=feedback,
                control=control,
                required_call_ids=required_call_ids,
                feedback_reserve_floor_bytes=feedback_reserve_floor_bytes,
            )

    limits = RunLimits(
        max_model_calls=5,
        max_request_bytes=24_000,
        max_duration=0.5,
        max_completion_duration=0.08,
        finalization_model_calls=1,
        finalization_seconds=0.25,
    )
    agent, _ = await setup(
        (read(), finish("Only value is established")),
        fields=("/value", "/details/extra"),
        limits=limits,
        store=store,
        context_builder=SlowExploration(store),
    )
    result = await agent.execute()
    assert closed.is_set()
    assert result.status is RunStatus.COMPLETED and result.task_outcome == "unverifiable"
    assert agent.state.model_calls == 2 and agent.state.tool_calls == 1


async def test_turn_preparer_cannot_spend_the_synthesis_reserve() -> None:
    closed = asyncio.Event()

    class SlowSecondPreparation:
        calls = 0

        async def prepare_turn(self, task: TaskInput) -> TurnPreparation:
            self.calls += 1
            if self.calls == 2:
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()
            return TurnPreparation(task.revision, 24_000)

    preparer = SlowSecondPreparation()
    agent, provider = await setup(
        (read(), finish("Only the established value is available")),
        fields=("/value", "/details/extra"),
        preparation=preparer,
        limits=RunLimits(
            max_model_calls=5,
            max_request_bytes=24_000,
            max_duration=0.5,
            max_completion_duration=0.08,
            finalization_model_calls=1,
            finalization_seconds=0.25,
        ),
    )
    result = await agent.execute()
    assert closed.is_set()
    assert result.status is RunStatus.COMPLETED and result.task_outcome == "unverifiable"
    assert preparer.calls == 2 and len(provider.requests) == 2
    assert "FINALIZATION" in provider.requests[-1].instructions


async def test_timeout_after_steering_does_not_synthesize_from_the_old_preparation() -> None:
    entered, closed = asyncio.Event(), asyncio.Event()

    class Preparation:
        calls = 0

        async def prepare_turn(self, task: TaskInput) -> TurnPreparation:
            self.calls += 1
            if self.calls > 1:
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()
            return TurnPreparation(task.revision, 24_000)

    agent, provider = await setup(
        (read(), finish("obsolete answer")),
        fields=("/value", "/details/extra"),
        preparation=Preparation(),
        limits=RunLimits(
            max_model_calls=5,
            max_request_bytes=24_000,
            max_duration=0.5,
            max_completion_duration=0.08,
            finalization_model_calls=1,
            finalization_seconds=0.25,
        ),
    )
    owner = asyncio.create_task(agent.execute())
    await asyncio.wait_for(entered.wait(), 1)
    await agent.apply_directive(TaskDirective(input_id="revision", text="Use a different target"))
    result = await owner
    assert closed.is_set() and agent.state.task.revision == 2
    assert result.status is RunStatus.BUDGET_EXHAUSTED and result.output is None
    assert len(provider.requests) == 1 and len(agent.state.records) == 1
    assert not any(isinstance(event.data, FinalizationStarted) for event in agent.events)


async def test_first_preparation_timeout_has_no_safe_view_to_finalize() -> None:
    closed = asyncio.Event()

    class Preparation:
        async def prepare_turn(self, task: TaskInput) -> TurnPreparation:
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()
            raise AssertionError("unreachable")

    agent, provider = await setup(
        (finish("unsupported"),),
        preparation=Preparation(),
        limits=RunLimits(
            max_model_calls=5,
            max_request_bytes=24_000,
            max_duration=0.5,
            finalization_model_calls=1,
            finalization_seconds=0.25,
        ),
    )
    result = await agent.execute()
    assert closed.is_set() and provider.requests == ()
    assert result.status is RunStatus.BUDGET_EXHAUSTED and result.output is None


async def test_preparer_dependency_timeout_is_not_a_reserve_deadline() -> None:
    class Preparation:
        calls = 0

        async def prepare_turn(self, task: TaskInput) -> TurnPreparation:
            self.calls += 1
            if self.calls == 2:
                raise TimeoutError("dependency deadline")
            return TurnPreparation(task.revision, 24_000)

    agent, provider = await setup(
        (read(), finish("must not publish")),
        fields=("/value", "/details/extra"),
        preparation=Preparation(),
    )
    result = await agent.execute()
    assert result.status is RunStatus.FAILED and result.output is None
    assert result.error is not None and result.error.category is ErrorCategory.TIMEOUT
    assert len(provider.requests) == 1 and len(agent.state.records) == 1
    assert not any(isinstance(event.data, FinalizationStarted) for event in agent.events)


async def test_external_cancel_during_reserved_turn_preparation_does_not_finalize() -> None:
    entered, closed = asyncio.Event(), asyncio.Event()

    class Preparation:
        calls = 0

        async def prepare_turn(self, task: TaskInput) -> TurnPreparation:
            self.calls += 1
            if self.calls == 2:
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()
            return TurnPreparation(task.revision, 24_000)

    agent, provider = await setup(
        (read(), finish("must not publish")),
        fields=("/value", "/details/extra"),
        preparation=Preparation(),
        limits=RunLimits(
            max_model_calls=5,
            max_request_bytes=24_000,
            max_duration=5,
            finalization_model_calls=1,
            finalization_seconds=2,
        ),
    )
    owner = asyncio.create_task(agent.execute())
    await asyncio.wait_for(entered.wait(), 1)
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    assert closed.is_set() and len(provider.requests) == 1
    assert agent.state.result is not None and agent.state.result.status is RunStatus.CANCELLED
    assert not any(isinstance(event.data, FinalizationStarted) for event in agent.events)


async def test_partial_text_delivery_allows_only_limited_synthesis() -> None:
    """整字段尚未送达不能阻断有限收尾,也不能冒充全部问题已有答案。"""
    import hashlib

    from weavria.core import EvidenceDelivery, EvidenceDeliveryManifest, EvidenceDeliveryRange

    store = InMemoryArtifactStore()
    long_read = ModelTurn(
        decision=ToolBatch(
            calls=(
                ToolCallAction(
                    call_id="read-1", tool_name="read", arguments={"key": "long source material"}
                ),
            )
        )
    )
    agent, provider = await setup((long_read, finish()), store=store)
    await agent.execute()
    record = agent.state.records[0]
    assert record.artifact is not None
    context = CompletionContext(
        "run",
        agent.state.task,
        FinishAction(output="candidate"),
        agent.state.records,
        store,
        provider.requests[0].task_observation,
    )
    request = ControlRequest(instructions="Finish", task=agent.state.task)
    manifest = EvidenceDeliveryManifest(
        task_revision=agent.state.task.revision,
        control_request_sha256=hashlib.sha256(request.model_dump_json().encode()).hexdigest(),
        transport_request_sha256="0" * 64,
        deliveries=(
            EvidenceDelivery(
                run_id="run",
                call_id=record.exchange.action.call_id,
                artifact_id=record.artifact.artifact_id,
                artifact_sha256=record.artifact.sha256,
                artifact_size_bytes=record.artifact.size_bytes,
                representation="excerpt",
                ranges=(EvidenceDeliveryRange(pointer="/value", kind="text", start=0, end=3),),
            ),
        ),
    )
    assessed = await NeedFinalizationPolicy().assess(context, request=request, manifest=manifest)
    assert assessed.mode == "limited"
    assert assessed.missing_need_ids
    assert assessed.delivery_gap is not None
    assert assessed.delivery_gap.pointer == "/value"
    assert not assessed.eligible  # 结构读取不升级为语义证明。
    wrong = manifest.model_copy(update={"control_request_sha256": "f" * 64})
    assert (
        await NeedFinalizationPolicy().assess(context, request=request, manifest=wrong)
    ).mode == "unavailable"
    # 原来源仅剩回执,完整回取页仍应提供同一来源的局部交付证据。
    from weavria.tools import ReadOnlyPolicy, ToolExecutor, artifact_read_tool

    executor = ToolExecutor("run", ToolRegistry((artifact_read_tool(),)), store, ReadOnlyPolicy())
    page_record = await executor.execute(
        ToolCallAction(
            call_id="page",
            tool_name="read_artifact",
            arguments={
                "artifact_id": record.artifact.artifact_id,
                "pointer": "/value",
                "length": 5,
            },
        ),
        max_duration=1,
        accepted_artifacts=(record.artifact,),
    )
    assert page_record.artifact is not None
    page_ref = page_record.artifact
    page_manifest = manifest.model_copy(
        update={
            "deliveries": (
                EvidenceDelivery(
                    run_id="run",
                    call_id="page",
                    artifact_id=page_ref.artifact_id,
                    artifact_sha256=page_ref.sha256,
                    artifact_size_bytes=page_ref.size_bytes,
                    representation="raw",
                ),
            )
        }
    )
    page_context = CompletionContext(
        "run",
        agent.state.task,
        FinishAction(output="candidate"),
        (*agent.state.records, page_record),
        store,
        provider.requests[0].task_observation,
    )
    page_assessed = await NeedFinalizationPolicy().assess(
        page_context, request=request, manifest=page_manifest
    )
    assert page_assessed.mode == "limited" and page_assessed.missing_need_ids
    page_context.close()
    context.close()


@pytest.mark.parametrize("outcome", ["improved", "budget", "timeout", "unchanged"])
async def test_synthesis_recompiles_once_and_only_selects_improved_coverage(
    outcome: str,
) -> None:
    from weavria.context import ContextBudgetError

    gap = RecoveryRange(
        call_id="read-1",
        source_sha256="a" * 64,
        pointer="/value",
        kind="text",
        start=0,
        end=1,
        value_sha256="b" * 64,
        value_bytes=3,
    )

    class Builder(EvidenceContextBuilder):
        attempts = 0
        selected = False

        async def build_control_request(
            self,
            *,
            base: ControlRequest,
            phase: str,
            records: tuple[ToolRecord, ...],
            max_request_bytes: int,
            required_call_ids: tuple[str, ...] = (),
            recovery_ranges: tuple[RecoveryRange, ...] = (),
            feedback_reserve_floor_bytes: int = 0,
        ) -> ControlEvidencePlan:
            return await self.build_control(
                run_id="run",
                instructions=base.instructions,
                task=base.task,
                task_observation=base.task_observation,
                records=records,
                max_request_bytes=max_request_bytes,
                feedback=base.feedback,
                control=base.control,
                required_call_ids=required_call_ids,
            )

        async def build_targeted_synthesis(
            self,
            *,
            base: ControlRequest,
            records: tuple[ToolRecord, ...],
            max_request_bytes: int,
            required_call_ids: tuple[str, ...],
            recovery_ranges: tuple[RecoveryRange, ...],
            delivery_gap: RecoveryRange,
        ) -> ControlEvidencePlan:
            self.attempts += 1
            assert delivery_gap == gap
            if outcome == "budget":
                raise ContextBudgetError(max_request_bytes + 1, max_request_bytes)
            if outcome == "timeout":
                raise TimeoutError
            return await self.build_control_request(
                base=base.model_copy(update={"instructions": base.instructions + " targeted"}),
                phase="synthesis",
                records=records,
                max_request_bytes=max_request_bytes,
                required_call_ids=required_call_ids,
            )

        def select_targeted_synthesis(self, plan: ControlEvidencePlan) -> None:
            assert plan.request.instructions.endswith(" targeted")
            self.selected = True

    class Policy:
        version = "test-targeted/1"

        async def assess(
            self,
            context: CompletionContext,
            *,
            request: ControlRequest | None,
            manifest: EvidenceDeliveryManifest | None,
        ) -> FinalizationAssessment:
            if not context.records:
                return FinalizationAssessment(False, "unavailable")
            if (
                outcome == "improved"
                and request is not None
                and request.instructions.endswith(" targeted")
            ):
                return FinalizationAssessment(True, "complete", ("read-1",))
            return FinalizationAssessment(
                True,
                "limited",
                ("read-1",),
                ("missing",),
                gap if request else None,
            )

    store = InMemoryArtifactStore()
    builder = Builder(store)
    agent, provider = await setup(
        (read(), finish()), store=store, context_builder=builder, finalization=Policy()
    )
    result = await agent.execute()
    assert result.status is RunStatus.COMPLETED
    assert builder.attempts == 1
    improved = outcome == "improved"
    assert builder.selected is improved
    assert agent.state.tool_calls == 1 and agent.state.model_calls == 2
    assert ("targeted" in provider.requests[-1].instructions) is improved
    assert (agent.state.finalization is not None) is improved


@pytest.mark.parametrize(
    ("max_calls", "max_tools", "reason"),
    [
        (3, 12, "finalization_prerequisite_model_reserve"),
        (5, 1, "finalization_prerequisite_tool_budget"),
        (3, 1, "finalization_prerequisite_model_reserve"),
        (5, 12, "completion_checked"),
    ],
)
async def test_publication_prerequisite_keeps_tools_open_or_reports_exhaustion(
    max_calls: int,
    max_tools: int,
    reason: str,
) -> None:
    class NeedsSecondRead:
        version = "two-reads/1"

        def can_finalize(self, records: tuple[ToolRecord, ...]) -> bool:
            return len(records) == 2

        async def verify(self, context: CompletionContext) -> CompletionDecision:
            return CompletionAccept(outcome="unverified")

    policy = LayeredCompletionPolicy(TaskObligationCompletionPolicy(), NeedsSecondRead())
    agent, provider = await setup(
        (read(), read("read-2"), finish()),
        limits=RunLimits(
            max_model_calls=max_calls,
            max_tool_calls=max_tools,
            finalization_model_calls=2,
            max_request_bytes=24_000,
        ),
        completion=policy,
    )
    result = await agent.execute()
    ended = agent.events[-1].data
    assert isinstance(ended, RunEnded) and ended.reason == reason
    if reason != "completion_checked":
        assert result.status is RunStatus.BUDGET_EXHAUSTED
        assert agent.state.finalization is None
        assert len(provider.requests) == 1
    else:
        assert result.status is RunStatus.COMPLETED
        assert agent.state.finalization is not None
        assert "FINALIZATION" not in provider.requests[1].instructions
        assert "FINALIZATION" in provider.requests[2].instructions


async def test_publication_precondition_at_time_reserve_retains_the_read() -> None:
    class SlowNextPreparation:
        attempts = 0

        async def prepare_turn(self, task: TaskInput) -> TurnPreparation:
            self.attempts += 1
            if self.attempts == 2:
                await asyncio.Event().wait()
            return TurnPreparation(task.revision, 24_000)

    class NeedsMore:
        version = "more/1"

        def can_finalize(self, records: tuple[ToolRecord, ...]) -> bool:
            return len(records) > 1

        async def verify(self, context: CompletionContext) -> CompletionDecision:
            raise AssertionError("no candidate should have been requested")

    # 仍有调用和工具配额,仅普通决策的期限先到。已接受的成功读取保留在事件中。
    agent, provider = await setup(
        (read(),),
        preparation=SlowNextPreparation(),
        limits=RunLimits(
            max_model_calls=6,
            max_tool_calls=4,
            max_request_bytes=24_000,
            finalization_model_calls=1,
            max_duration=0.5,
            finalization_seconds=0.25,
        ),
        completion=NeedsMore(),
    )
    result = await agent.execute()
    ended = agent.events[-1].data
    assert result.status is RunStatus.BUDGET_EXHAUSTED
    assert isinstance(ended, RunEnded) and ended.reason == "finalization_prerequisite_time_reserve"
    assert len(provider.requests) == len(agent.state.records) == 1
    assert agent.state.records[0].artifact is not None


class ClockWithOffset(SystemClock):
    elapsed = 0.0

    def monotonic(self) -> float:
        return self.elapsed


@pytest.mark.parametrize("deadline", ["reserve", "hard", "wall_clock"])
async def test_queued_calls_do_not_discard_fast_sibling_at_exploration_deadline(
    deadline: str,
) -> None:
    clock = ClockWithOffset()
    finished = asyncio.Event()
    invoked: list[str] = []

    async def read_source(args: Input, ctx: ToolContext) -> Output:
        invoked.append(args.key)
        if args.key == "slow":
            try:
                await asyncio.Event().wait()
            finally:
                # 慢调用由真实工具超时取消。把单调钟移到探索或父期限之后,
                # 可精确重现最后一个并行组结束时仍有排队调用的现场。
                clock.elapsed = 12 if deadline == "hard" else 6
                finished.set()
        return Output(value=args.key)

    tools = ToolRegistry(
        tuple(
            TypedTool(
                name=name,
                version="1",
                description="Read source",
                input_type=Input,
                output_type=Output,
                execute=read_source,
                timeout_seconds=10 if deadline == "wall_clock" else 0.08,
            )
            for name in ("read", "queued")
        )
    )
    calls = tuple(
        ToolCallAction(call_id=key, tool_name=name, arguments={"key": key})
        for key, name in (
            ("fast", "read"),
            ("slow", "read"),
            ("late", "queued"),
            ("last", "queued"),
        )
    )
    agent, provider = await setup(
        (
            ModelTurn(decision=ToolBatch(calls=calls)),
            finish("fast confirmed; other sources unknown"),
        ),
        fields=("/value", "/details/extra"),
        tools=tools,
        clock=SystemClock() if deadline == "wall_clock" else clock,
        scheduling=ToolScheduling(2, frozenset({"read"})),
        limits=RunLimits(
            max_duration=2 if deadline == "wall_clock" else 10,
            max_request_bytes=24000,
            finalization_model_calls=1,
            finalization_seconds=5,
            max_completion_duration=1,
        ),
    )
    result = await agent.execute()
    assert finished.is_set() and sorted(invoked) == ["fast", "slow"]
    assert agent.state.tool_calls == 2
    assert [e.data.call_id for e in agent.events if isinstance(e.data, ToolStarted)] == [
        "fast",
        "slow",
    ]
    fast, slow = agent.state.records
    assert fast.artifact and isinstance(slow.exchange.observation, ToolFailedObservation)
    assert slow.exchange.observation.error.category is ErrorCategory.TIMEOUT
    if deadline == "hard":
        assert result.status is RunStatus.BUDGET_EXHAUSTED and result.output is None
        assert len(provider.requests) == 1
        return
    assert result.status is RunStatus.COMPLETED
    assert result.task_outcome == "unverifiable"
    assert agent.state.finalization and agent.state.finalization.mode == "limited"
    assert agent.state.finalization.evidence_call_ids == ("fast",)
    feedback = provider.requests[-1].feedback
    assert feedback and [(c.call_id, c.status) for c in feedback.calls] == [
        ("fast", "succeeded"),
        ("slow", "failed"),
        ("late", "skipped"),
        ("last", "skipped"),
    ]
    skipped = [e.data for e in agent.events if isinstance(e.data, CallSkipped)]
    assert [(item.call_id, item.reason) for item in skipped] == [
        ("late", "exploration_deadline"),
        ("last", "exploration_deadline"),
    ]
    replayed = None
    for e in agent.events:
        if replayed and isinstance(e.data, CallSkipped) and e.data.call_id == "last":
            with pytest.raises(EventAcceptanceError):
                reduce_event(replayed, e.model_copy(update={"data": ToolStarted(call_id="last")}))
            with pytest.raises(EventAcceptanceError):
                reduce_event(
                    replayed,
                    e.model_copy(update={"data": e.data.model_copy(update={"call_id": "late"})}),
                )
        replayed = reduce_event(replayed, e)
    assert replayed == agent.state


@pytest.mark.parametrize("failure", ["timeout", "dependency", "cancel"])
async def test_uncommitted_settlement_prevents_synthesis(failure: str) -> None:
    started, closed = asyncio.Event(), asyncio.Event()

    class Settler:
        async def prepare_turn(self, task: TaskInput) -> TurnPreparation:
            return TurnPreparation(task.revision, 24_000)

        async def settle_turn(self, task: TaskInput) -> None:
            started.set()
            try:
                if failure == "dependency":
                    raise TimeoutError("storage failure")
                await asyncio.Event().wait()
            finally:
                closed.set()

    agent, provider = await setup(
        (read(), finish("must not run")),
        preparation=Settler(),
        limits=RunLimits(
            max_duration=0.6,
            finalization_seconds=0.3,
            finalization_model_calls=1,
            max_completion_duration=0.05,
            max_request_bytes=24000,
        ),
    )
    work = asyncio.create_task(agent.execute())
    await asyncio.wait_for(started.wait(), 1)
    if failure == "cancel":
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
    else:
        await work
    ended = agent.events[-1].data
    assert isinstance(ended, RunEnded)
    assert (
        ended.reason
        == {
            "timeout": "finalization_settlement_timeout",
            "dependency": "dependency_timeout",
            "cancel": "cancelled",
        }[failure]
    )
    assert closed.is_set() and len(provider.requests) == 1 and agent.state.records[0].artifact
    assert not agent.state.finalization


async def test_start_commit_that_exhausts_exploration_does_not_enter_the_backend() -> None:
    clock = ClockWithOffset()
    invoked: list[str] = []

    class SlowStart:
        async def append(self, event: ControlEvent) -> None:
            if isinstance(event.data, ToolStarted) and event.data.call_id == "delayed":
                await asyncio.sleep(0)
                clock.elapsed = 6

    async def run(args: Input, ctx: ToolContext) -> Output:
        invoked.append(args.key)
        return Output(value=args.key)

    calls = tuple(
        ToolCallAction(call_id=key, tool_name="read", arguments={"key": key})
        for key in ("fast", "delayed", "late")
    )
    tools = ToolRegistry(
        (
            TypedTool(
                name="read",
                version="1",
                description="Read manifest",
                input_type=Input,
                output_type=Output,
                execute=run,
            ),
        )
    )
    agent, _ = await setup(
        (ModelTurn(decision=ToolBatch(calls=calls)), finish("Only fast is available")),
        fields=("/value", "/details/extra"),
        tools=tools,
        clock=clock,
        journal=SlowStart(),
        limits=RunLimits(
            max_duration=10,
            finalization_seconds=5,
            finalization_model_calls=1,
            max_request_bytes=24000,
        ),
    )
    result = await agent.execute()
    assert result.status is RunStatus.COMPLETED and invoked == ["fast"]
    assert agent.state.tool_calls == 2
    committed = agent.state.records[-1]
    assert committed.exchange.action.call_id == "delayed"
    assert isinstance(committed.exchange.observation, ToolFailedObservation)
    assert committed.exchange.observation.error.category is ErrorCategory.TIMEOUT
    assert committed.authorization is None and committed.artifact is None
    assert [e.data.call_id for e in agent.events if isinstance(e.data, CallSkipped)] == ["late"]


def test_deadline_skip_is_a_versioned_wire_fact() -> None:
    old = CallSkipped(call_id="a")
    assert CallSkipped.model_validate_json(old.model_dump_json()).model_dump() == {
        "schema_version": 1,
        "kind": "call_skipped",
        "reason": "task_changed",
        "call_id": "a",
    }
    with pytest.raises(ValueError):
        CallSkipped(call_id="a", reason="exploration_deadline")
    with pytest.raises(ValueError):
        CallSkipped(schema_version=2, call_id="a")
