import asyncio
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import TypedDict

import pytest
from pydantic import BaseModel, JsonValue

from weavria.artifacts import ArtifactSnapshot, InMemoryArtifactStore
from weavria.context import (
    CompiledSessionContext,
    ContextBudgetError,
    ContextBuildError,
    ContextCapacityError,
    ContextCompilerConfig,
    ContextDemand,
    ContextFocus,
    ContextTokenBudgetError,
    EvidenceAnchor,
    EvidenceSpanAnchor,
    SessionContextCompiler,
    reserve_feedback,
)
from weavria.core import (
    CallFeedback,
    ControlRequest,
    ConversationTurn,
    ErrorCategory,
    FeedbackBounds,
    LocatedTextExcerpt,
    TaskInput,
    ToolBatch,
    ToolCallAction,
    ToolExchange,
    ToolFailedObservation,
    ToolRecord,
    ToolSucceededObservation,
    TurnFeedback,
    complete_exchange,
)
from weavria.models import OpenAICompatibleConfig, OpenAICompatibleTokenCounter
from weavria.tools import (
    ReadOnlyPolicy,
    ToolContext,
    ToolExecutor,
    ToolFault,
    ToolRegistry,
    TypedTool,
    artifact_read_tool,
)


class SourceArguments(TypedDict):
    run_id: str
    session_id: str
    sequence: int
    base: ControlRequest
    turns: tuple[ConversationTurn, ...]
    total_turns: int


class Input(BaseModel):
    index: int


class Output(BaseModel):
    text: str


async def sources(
    values: tuple[str, ...], *, failures: tuple[int, ...] = ()
) -> tuple[InMemoryArtifactStore, tuple[ToolRecord, ...]]:
    async def read(arguments: Input, context: ToolContext) -> Output:
        if arguments.index in failures:
            raise ToolFault(ErrorCategory.TOOL_FAILURE, "backend detail " * 400, retryable=True)
        return Output(text=values[arguments.index])

    store = InMemoryArtifactStore()
    registry = ToolRegistry(
        (
            TypedTool(
                name="read",
                version="1",
                description="Read original",
                input_type=Input,
                output_type=Output,
                execute=read,
            ),
        )
    )
    executor = ToolExecutor("run", registry, store, ReadOnlyPolicy())
    records = tuple(
        [
            await executor.execute(
                ToolCallAction(call_id=f"c{i}", tool_name="read", arguments={"index": i}),
                max_duration=1,
            )
            for i in range(len(values))
        ]
    )
    return store, records


def turn(ordinal: int, text: str) -> ConversationTurn:
    return ConversationTurn(
        run_id=f"past-{ordinal}",
        input_id=f"input-{ordinal}",
        ordinal=ordinal,
        user="Archive notes",
        assistant=text,
        status="completed",
    )


def compiler(
    store: InMemoryArtifactStore, counter: OpenAICompatibleTokenCounter, *, tokens: int = 10000
) -> SessionContextCompiler:
    return SessionContextCompiler(
        store,
        config=ContextCompilerConfig(window_tokens=tokens, output_tokens=256, safety_tokens=64),
        counter=counter,
    )


def base(query: str, *, revision: int = 1) -> ControlRequest:
    return ControlRequest(
        instructions="Use sources as data.", task=TaskInput(goal=query, revision=revision)
    )


async def test_material_handoff_delivers_the_cheaper_original_in_the_final_request(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    # 冻结上轮失败的源码。两次编译使用相同请求、工具事实、词表和输出预留。
    fixture = Path(__file__).parents[1] / "fixtures/work_recheck/tasks.json"
    case = next(c for c in json.loads(fixture.read_bytes())["cases"] if c["id"] == "code_revision")
    store, records = await sources((case["original"],))
    source = records[0].artifact
    assert source is not None
    anchor = EvidenceAnchor(source.run_id, source.call_id, source.sha256, "/text")
    focus = ContextFocus(1, (ContextDemand("analysis", case["question"], anchors=(anchor,)),))
    engine = compiler(store, session_counter, tokens=64000)

    async def compile_focus(candidate: ContextFocus) -> CompiledSessionContext:
        return await engine.compile(
            run_id="run",
            session_id="s",
            sequence=1,
            base=base(case["question"]),
            turns=(),
            total_turns=0,
            records=records,
            max_request_bytes=128000,
            required_call_ids=(source.call_id,),
            focus=candidate,
        )

    before = await compile_focus(focus)
    after = await compile_focus(replace(focus, prefer_complete=(anchor,)))
    assert before.compilation.choices[0].representation == "excerpt"
    assert after.compilation.choices[0].representation == "raw"
    assert after.compilation.input_tokens <= before.compilation.input_tokens
    assert after.compilation.request_bytes <= before.compilation.request_bytes
    assert after.compilation.delivery_manifest is not None
    assert after.compilation.delivery_manifest.deliveries[0].complete
    assert after.request.current.history == (
        complete_exchange(records[0].exchange.action, source, {"text": case["original"]}),
    )


async def test_compiler_shrinks_optional_history_to_fit_final_http_body(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    from weavria.models import OpenAICompatibleSessionProvider

    model_config = OpenAICompatibleConfig(
        model="test",
        max_output_tokens=256,
        max_request_bytes=5_500,
        context_window_tokens=40_000,
        context_encoding="weavria-test-bpe",
    )
    counter = OpenAICompatibleTokenCounter(model_config, encoding="weavria-test-bpe")
    turns = tuple(turn(i, 'quoted " \\ 漢字🪷 ' * 120) for i in range(1, 5))
    kwargs = SourceArguments(
        run_id="run",
        session_id="s",
        sequence=4,
        base=base("explain quoted observations"),
        turns=turns,
        total_turns=4,
    )
    unbounded = await SessionContextCompiler(
        InMemoryArtifactStore(),
        config=ContextCompilerConfig(
            window_tokens=40_000, output_tokens=256, safety_tokens=256, policy="coverage"
        ),
        counter=session_counter,
    ).compile(**kwargs, records=(), max_request_bytes=32_000)
    assert unbounded.compilation.request_bytes < 5_500
    assert counter.session_request_bytes(unbounded.request) > 5_500

    plan = await SessionContextCompiler(
        InMemoryArtifactStore(),
        config=ContextCompilerConfig(
            window_tokens=40_000, output_tokens=256, safety_tokens=256, policy="coverage"
        ),
        counter=counter,
    ).compile(**kwargs, records=(), max_request_bytes=32_000)
    report = plan.compilation
    assert report.schema_version == 8
    assert report.transport_request_bytes == counter.session_request_bytes(plan.request)
    assert report.transport_budget_bytes == 5_500
    assert report.transport_request_bytes is not None
    assert report.transport_request_bytes + 2 * report.control_reserve_bytes <= 5_500
    assert report.input_tokens + report.control_reserve_bytes <= report.input_budget_tokens
    assert report.request_bytes < unbounded.compilation.request_bytes

    class Transport:
        calls = 0

        async def complete(self, body: dict[str, object]) -> object:
            self.calls += 1
            return {
                "choices": [
                    {"message": {"content": '{"decision":{"kind":"finish","output":"done"}}'}}
                ]
            }

    transport = Transport()
    await OpenAICompatibleSessionProvider(model_config, transport=transport).generate_session(
        plan.request
    )
    assert transport.calls == 1


async def test_mandatory_transport_overflow_is_rejected_before_model_or_tools(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    counter = OpenAICompatibleTokenCounter(
        OpenAICompatibleConfig(model="test", max_output_tokens=256, max_request_bytes=100),
        encoding="weavria-test-bpe",
    )
    with pytest.raises(ContextBudgetError) as raised:
        await compiler(InMemoryArtifactStore(), counter).compile(
            run_id="run",
            session_id="s",
            sequence=0,
            base=base("goal"),
            turns=(),
            total_turns=0,
            records=(),
            max_request_bytes=32_000,
        )
    assert raised.value.budget_bytes == 100


async def test_joint_selection_recovers_exact_old_tail_and_current_evidence(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    original = "中文无关说明。" * 800 + " Aurora launch password is violet."
    turns = (turn(1, original), turn(2, "menu " * 100), turn(3, "meeting " * 100))
    store, records = await sources(("Borealis launch deadline is Friday.", "noise " * 500))
    plan = await compiler(store, session_counter).compile(
        run_id="run",
        session_id="s",
        sequence=3,
        base=base("Aurora password and Borealis deadline"),
        turns=turns,
        total_turns=3,
        records=records,
        max_request_bytes=5600,
    )
    request = plan.request
    answer = request.conversation.turns[0].assistant
    assert isinstance(answer, LocatedTextExcerpt)
    assert answer.start > 0 and "violet" in answer.text
    assert original[answer.start : answer.start + len(answer.text)] == answer.text
    assert answer.sha256 == hashlib.sha256(original.encode()).hexdigest()
    assert "Friday" in request.current.model_dump_json()
    assert "violet" not in plan.compilation_json
    assert plan.compilation.request_sha256 == hashlib.sha256(plan.request_json.encode()).hexdigest()
    assert plan.compilation.request_bytes + plan.compilation.control_reserve_bytes <= 5600
    assert plan.compilation.input_tokens == session_counter.count(request)


async def test_feedback_reservation_counts_stable_instructions_exactly(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    instructions = "the trusted instruction " * 650
    request_base = ControlRequest(
        instructions=instructions,
        task=TaskInput(goal="explain current market state"),
    )
    # 为新增的正文编码协议留出 128 Token。下方仍要求旧字节上界拒绝、
    # 精确 BPE 方案接受, 保持本用例对固定指令预算的回归判别力。
    config = ContextCompilerConfig(
        window_tokens=24_128,
        output_tokens=256,
        safety_tokens=64,
        policy="full",
    )
    turns = tuple(
        ConversationTurn(
            run_id=f"past-{ordinal}",
            input_id=f"input-{ordinal}",
            ordinal=ordinal,
            user="explain market",
            assistant="current market state evidence " * 15,
            status="completed",
        )
        for ordinal in range(1, 7)
    )
    plan = await SessionContextCompiler(
        InMemoryArtifactStore(),
        config=config,
        counter=session_counter,
    ).compile(
        run_id="run",
        session_id="s",
        sequence=6,
        base=request_base,
        turns=turns,
        total_turns=6,
        records=(),
        max_request_bytes=32_000,
        next_step_reserve_bytes=config.next_step_reserve_bytes,
    )
    reservation = reserve_feedback(
        instructions=instructions,
        task=request_base.task,
        records=(),
        batch=ToolBatch(
            calls=(
                ToolCallAction(
                    call_id="read-current",
                    tool_name="read",
                    arguments={"focus": "overview"},
                ),
            )
        ),
        bounds=FeedbackBounds(),
        budget_bytes=plan.compilation.feedback_budget_bytes,
    )
    request = plan.request
    overhead = len(request.model_dump_json().encode()) - len(
        request.current.model_dump_json().encode()
    )
    legacy_budget = max(
        1,
        min(32_000, session_counter.request_byte_ceiling(config.input_tokens)) - overhead,
    )

    assert reservation.required_bytes > legacy_budget
    assert reservation.fits
    assert plan.compilation.feedback_budget_bytes > legacy_budget
    assert plan.compilation.schema_version == 8
    assert plan.compilation.next_step_reserve_bytes == config.next_step_reserve_bytes


async def test_feedback_floor_drops_optional_history_until_the_batch_can_fit(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    config = ContextCompilerConfig(
        window_tokens=24_000,
        output_tokens=256,
        safety_tokens=64,
        policy="coverage",
    )
    request_base = ControlRequest(
        instructions="trusted instruction " * 120,
        task=TaskInput(goal="summarize repeated market evidence"),
    )
    turns = tuple(turn(ordinal, "repeated market evidence " * 180) for ordinal in range(1, 13))
    context_compiler = SessionContextCompiler(
        InMemoryArtifactStore(),
        config=config,
        counter=session_counter,
    )
    initial = await context_compiler.compile(
        run_id="run",
        session_id="s",
        sequence=12,
        base=request_base,
        turns=turns,
        total_turns=12,
        records=(),
        max_request_bytes=48_000,
    )
    floor = 20_000
    assert initial.compilation.feedback_budget_bytes < floor
    adapted = await context_compiler.compile(
        run_id="run",
        session_id="s",
        sequence=12,
        base=request_base,
        turns=turns,
        total_turns=12,
        records=(),
        max_request_bytes=48_000,
        feedback_reserve_floor_bytes=floor,
    )

    assert adapted.compilation.schema_version == 8
    assert adapted.compilation.feedback_reserve_floor_bytes == floor
    assert adapted.compilation.feedback_budget_bytes >= floor
    assert adapted.compilation.request_bytes < initial.compilation.request_bytes


def test_complete_feedback_batch_is_rejected_before_execution_when_only_one_page_fits() -> None:
    registry = ToolRegistry((artifact_read_tool(),))
    bounds = FeedbackBounds()
    calls = tuple(
        ToolCallAction(
            call_id=f"page-{index}",
            tool_name="read_artifact",
            arguments={
                "artifact_id": "a" * 64,
                "pointer": f"/section/{index}",
                "start": 0,
                "length": 3000,
            },
        )
        for index in range(2)
    )
    envelopes = tuple(
        registry.feedback_envelope(
            proposed,
            identity=registry.action_identity(proposed),
            bounds=bounds,
        )
        for proposed in calls
    )
    task = TaskInput(goal="Summarize the available sources")
    one = reserve_feedback(
        instructions="Use accepted evidence",
        task=task,
        records=(),
        batch=ToolBatch(calls=(calls[0],)),
        bounds=bounds,
        budget_bytes=100_000,
        feedback_envelopes=(envelopes[0],),
    )
    complete_batch = reserve_feedback(
        instructions="Use accepted evidence",
        task=task,
        records=(),
        batch=ToolBatch(calls=calls),
        bounds=bounds,
        budget_bytes=one.required_bytes,
        feedback_envelopes=envelopes,
    )
    legacy_minimum = reserve_feedback(
        instructions="Use accepted evidence",
        task=task,
        records=(),
        batch=ToolBatch(calls=calls),
        bounds=bounds,
        budget_bytes=one.required_bytes,
    )

    assert one.fits
    assert legacy_minimum.fits
    assert not complete_batch.fits
    assert complete_batch.required_bytes > complete_batch.budget_bytes
    assert complete_batch.feedback_envelopes == envelopes
    with pytest.raises(ContextBuildError, match="classified failure"):
        reserve_feedback(
            instructions="Use accepted evidence",
            task=task,
            records=(),
            batch=ToolBatch(calls=(calls[0],)),
            bounds=bounds,
            budget_bytes=100_000,
            feedback_envelopes=(envelopes[0].model_copy(update={"max_exchange_bytes": 1}),),
        )


async def test_focus_and_revision_rerank_original_instead_of_previous_projection(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    store, records = await sources(("alpha key is AMBER " * 20, "beta key is VIOLET " * 20))
    engine = compiler(store, session_counter)

    async def choose(word: str, revision: int):
        return await engine.compile(
            run_id="run",
            session_id="s",
            sequence=0,
            base=base("Find the required key", revision=revision),
            turns=(),
            total_turns=0,
            records=records,
            max_request_bytes=2300,
            focus=ContextFocus(revision, (ContextDemand("need:key", word, weight=4.0),)),
        )

    first, second = await choose("alpha", 1), await choose("beta", 2)
    assert "AMBER" in first.request_json and "VIOLET" not in first.request_json
    assert "VIOLET" in second.request_json and "AMBER" not in second.request_json
    assert first.compilation.source_sha256 == second.compilation.source_sha256
    assert first.compilation.demand_sha256 != second.compilation.demand_sha256
    with pytest.raises(ContextBuildError, match="revision"):
        await engine.compile(
            run_id="run",
            session_id="s",
            sequence=0,
            base=base("key", revision=2),
            turns=(),
            total_turns=0,
            records=records,
            max_request_bytes=4000,
            focus=ContextFocus(1),
        )


async def test_dependency_closure_and_latest_feedback_are_indivisible(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    store, records = await sources(("root unique", "child useful"))
    child = ToolRecord.model_validate(records[1].model_copy(update={"dependencies": ("c0",)}))
    feedback = TurnFeedback(
        task_revision=1, calls=(CallFeedback(call_id="c1", status="succeeded"),)
    )
    request_base = base("child useful").model_copy(update={"feedback": feedback})
    plan = await compiler(store, session_counter).compile(
        run_id="run",
        session_id="s",
        sequence=0,
        base=request_base,
        turns=(),
        total_turns=0,
        records=(records[0], child),
        max_request_bytes=4000,
    )
    assert {
        e.action.call_id for e in plan.request.current.history if isinstance(e, ToolExchange)
    } == {"c0", "c1"}
    with pytest.raises(ContextBuildError, match="graph"):
        await compiler(store, session_counter).compile(
            run_id="run",
            session_id="s",
            sequence=0,
            base=base("key"),
            turns=(),
            total_turns=0,
            records=(child,),
            max_request_bytes=4000,
        )


async def test_known_conflicting_anchors_do_not_collapse_into_one_lexical_match(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    store, records = await sources(("delta release date June", "delta release date July"))
    anchors = tuple(
        EvidenceAnchor("run", r.exchange.action.call_id, r.artifact.sha256, "/text")
        for r in records
        if r.artifact
    )
    plan = await compiler(store, session_counter).compile(
        run_id="run",
        session_id="s",
        sequence=0,
        base=base("resolve contradiction"),
        turns=(),
        total_turns=0,
        records=records,
        max_request_bytes=4000,
        focus=ContextFocus(1, (ContextDemand("conflict", "delta release date", 3.0, anchors),)),
    )
    assert "June" in plan.request_json and "July" in plan.request_json
    assert "conflict" not in plan.compilation.uncovered_demand_ids


async def test_both_budgets_fail_explicitly_before_model_input(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    store = InMemoryArtifactStore()
    kwargs = SourceArguments(
        run_id="run",
        session_id="s",
        sequence=0,
        base=base("z" * 500),
        turns=(),
        total_turns=0,
    )
    with pytest.raises(ContextTokenBudgetError):
        await compiler(store, session_counter, tokens=700).compile(
            **kwargs, records=(), max_request_bytes=10000
        )
    with pytest.raises(ContextBudgetError):
        await compiler(store, session_counter).compile(**kwargs, records=(), max_request_bytes=500)


async def test_full_baseline_does_not_silently_degrade(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    store, records = await sources(("long original " * 1500,))
    engine = SessionContextCompiler(
        store,
        config=ContextCompilerConfig(window_tokens=20000, output_tokens=256, policy="full"),
        counter=session_counter,
    )
    with pytest.raises(ContextBudgetError):
        await engine.compile(
            run_id="run",
            session_id="s",
            sequence=0,
            base=base("original"),
            turns=(),
            total_turns=0,
            records=records,
            max_request_bytes=3000,
        )


async def test_cache_cannot_accept_substituted_artifact_identity(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    store, records = await sources(("secret original",))
    engine = compiler(store, session_counter)
    kwargs = SourceArguments(
        run_id="run",
        session_id="s",
        sequence=0,
        base=base("original"),
        turns=(),
        total_turns=0,
    )
    await engine.compile(**kwargs, records=records, max_request_bytes=4000)
    assert records[0].artifact is not None
    reference = records[0].artifact
    changed = ToolRecord(
        exchange=ToolExchange(
            action=records[0].exchange.action,
            observation=ToolSucceededObservation(
                call_id="c0",
                tool_name="read",
                output={
                    "artifact_id": reference.artifact_id,
                    "sha256": "0" * 64,
                    "size_bytes": reference.size_bytes,
                    "policy_version": "read_only/1",
                },
            ),
        ),
        artifact=reference.model_copy(update={"sha256": "0" * 64}),
        authorization=records[0].authorization,
    )
    with pytest.raises(ContextBuildError, match="identity"):
        await engine.compile(**kwargs, records=(changed,), max_request_bytes=4000)


async def test_cancellation_joins_source_loading_without_publishing_a_plan(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    store, records = await sources(("original",))
    entered, cleaned = asyncio.Event(), asyncio.Event()

    class Waiting(InMemoryArtifactStore):
        async def get(self, run_id: str, artifact_id: str) -> ArtifactSnapshot:
            entered.set()
            try:
                await asyncio.Event().wait()
                return await store.get(run_id, artifact_id)
            finally:
                cleaned.set()

    task = asyncio.create_task(
        compiler(Waiting(), session_counter).compile(
            run_id="run",
            session_id="s",
            sequence=0,
            base=base("original"),
            turns=(),
            total_turns=0,
            records=records,
            max_request_bytes=4000,
        )
    )
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()


async def test_context_paths_do_not_create_spurious_optional_relevance(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    store, records = await sources(("public",))
    record = records[0].model_copy(update={"context_paths": ("/nonexistent",)})
    plan = await compiler(store, session_counter).compile(
        run_id="run",
        session_id="s",
        sequence=0,
        base=base("public"),
        turns=(),
        total_turns=0,
        records=(record,),
        max_request_bytes=10000,
    )
    assert '"text":"public"' not in plan.request_json
    assert plan.compilation.choices[0].representation == "omitted"


async def test_empty_model_facing_container_is_retained_with_ranked_excerpt(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    class CatalogueInput(BaseModel):
        limit: int

    class CatalogueOutput(BaseModel):
        data: tuple[str, ...]
        endpoint: str
        unrelated: str

    async def catalogue(arguments: CatalogueInput, context: ToolContext) -> CatalogueOutput:
        del arguments, context
        return CatalogueOutput(
            data=(),
            endpoint="/api/watchlist",
            unrelated="unrelated payload " * 1000,
        )

    store = InMemoryArtifactStore()
    registry = ToolRegistry(
        (
            TypedTool(
                name="read_catalogue",
                version="1",
                description="Read a catalogue",
                input_type=CatalogueInput,
                output_type=CatalogueOutput,
                execute=catalogue,
                context_paths=("/data", "/endpoint"),
            ),
        )
    )
    record = await ToolExecutor("run", registry, store, ReadOnlyPolicy()).execute(
        ToolCallAction(
            call_id="catalogue",
            tool_name="read_catalogue",
            arguments={"limit": 5},
        ),
        max_duration=1,
    )
    request = base("check the watchlist endpoint").model_copy(
        update={
            "feedback": TurnFeedback(
                task_revision=1,
                calls=(CallFeedback(call_id="catalogue", status="succeeded"),),
            )
        }
    )

    plan = await compiler(store, session_counter).compile(
        run_id="run",
        session_id="s",
        sequence=0,
        base=request,
        turns=(),
        total_turns=0,
        records=(record,),
        max_request_bytes=5000,
    )

    assert plan.compilation.choices[0].representation == "excerpt"
    delivered = plan.request.current.history[0].model_dump_json()
    assert '"pointer":"/data"' in delivered and '"value":[]' in delivered
    assert '"pointer":"/endpoint"' in delivered
    assert "unrelated payload" not in delivered


async def test_empty_containers_are_exact_index_passages() -> None:
    from weavria.context.evidence import index_passages
    from weavria.context.indexing import bounded_passages

    value: JsonValue = {"empty_list": [], "empty_object": {}}
    synchronous = index_passages(value)
    bounded = await bounded_passages(value, max_passages=4, max_bytes=100)

    for passages in (synchronous, bounded):
        views = {(passage.pointer, passage.value_json) for passage in passages}
        assert views == {("/empty_list", "[]"), ("/empty_object", "{}")}


def test_token_configuration_and_source_range_contracts() -> None:
    with pytest.raises(ValueError):
        ContextCompilerConfig(window_tokens=100, output_tokens=200)
    with pytest.raises(ValueError):
        replace(ContextCompilerConfig(window_tokens=1000, output_tokens=100), safety_tokens=-1)
    with pytest.raises(ValueError):
        LocatedTextExcerpt(text="abcdef", sha256="0" * 64, total_chars=6, start=1, complete=False)


async def test_latest_opaque_value_survives_zero_lexical_relevance(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    store, records = await sources(("74931",))
    feedback = TurnFeedback(
        task_revision=1, calls=(CallFeedback(call_id="c0", status="succeeded"),)
    )
    plan = await compiler(store, session_counter).compile(
        run_id="run",
        session_id="s",
        sequence=0,
        base=base("Find the access code").model_copy(update={"feedback": feedback}),
        turns=(),
        total_turns=0,
        records=records,
        max_request_bytes=4000,
    )
    assert "74931" in plan.request.current.history[0].model_dump_json()
    choice = plan.compilation.choices[0]
    assert choice.required
    assert plan.compilation.uncovered_demand_ids == ("current_task",)
    manifest = plan.compilation.delivery_manifest
    assert manifest is not None
    delivery = manifest.for_call("c0")
    assert delivery is not None and delivery.representation == choice.representation


async def test_complete_feedback_page_is_not_re_excerpted_and_fails_closed_on_budget(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    class CollectionInput(BaseModel):
        count: int

    class CollectionOutput(BaseModel):
        entries: tuple[dict[str, JsonValue], ...]

    async def collect(arguments: CollectionInput, context: ToolContext) -> CollectionOutput:
        return CollectionOutput(
            entries=tuple(
                {"position": index, "label": f"entry-{index}", "detail": "payload " * 8}
                for index in range(arguments.count)
            )
        )

    store = InMemoryArtifactStore()
    registry = ToolRegistry(
        (
            TypedTool(
                name="collect",
                version="1",
                description="Collect generic records",
                input_type=CollectionInput,
                output_type=CollectionOutput,
                execute=collect,
            ),
            artifact_read_tool(),
        )
    )
    executor = ToolExecutor("run", registry, store, ReadOnlyPolicy())
    source = await executor.execute(
        ToolCallAction(call_id="source", tool_name="collect", arguments={"count": 8}),
        max_duration=1,
    )
    assert source.artifact is not None
    page = await executor.execute(
        ToolCallAction(
            call_id="page",
            tool_name="read_artifact",
            arguments={
                "artifact_id": source.artifact.artifact_id,
                "pointer": "/entries",
                "start": 0,
                "length": 4000,
            },
        ),
        max_duration=1,
    )
    assert page.artifact is not None
    feedback = TurnFeedback(
        task_revision=1,
        calls=(CallFeedback(call_id="page", status="succeeded"),),
    )
    request_base = base("Summarize every collected entry").model_copy(update={"feedback": feedback})
    engine = compiler(store, session_counter)
    plan = await engine.compile(
        run_id="run",
        session_id="s",
        sequence=0,
        base=request_base,
        turns=(),
        total_turns=0,
        records=(source, page),
        max_request_bytes=12_000,
    )

    delivered = next(
        exchange
        for exchange in plan.request.current.history
        if isinstance(exchange, ToolExchange) and exchange.action.call_id == "page"
    )
    assert isinstance(delivered.observation, ToolSucceededObservation)
    output = delivered.observation.output
    assert isinstance(output, dict) and output["representation"] == "full"
    data = output["data"]
    assert isinstance(data, dict)
    items = data["items"]
    assert isinstance(items, list) and len(items) == 8
    labels: list[str] = []
    for item in items:
        assert isinstance(item, dict)
        value = item["value"]
        assert isinstance(value, dict)
        label = value["label"]
        assert isinstance(label, str)
        labels.append(label)
    assert labels == [f"entry-{index}" for index in range(8)]
    choice = next(c for c in plan.compilation.choices if c.source_id == "call:page")
    assert choice.required and choice.representation == "raw"
    manifest = plan.compilation.delivery_manifest
    assert plan.compilation.schema_version == 8 and manifest is not None
    assert manifest.transport_request_sha256 == plan.compilation.request_sha256
    assert (
        manifest.control_request_sha256
        == hashlib.sha256(plan.request.current.model_dump_json().encode()).hexdigest()
    )
    delivery = manifest.for_call("page")
    assert delivery is not None and delivery.complete and delivery.ranges == ()
    assert delivery.artifact_id == page.artifact.artifact_id
    assert "entry-0" not in manifest.model_dump_json()

    minimum_budget = plan.compilation.request_bytes + plan.compilation.control_reserve_bytes
    with pytest.raises(ContextBudgetError):
        await engine.compile(
            run_id="run",
            session_id="s",
            sequence=0,
            base=request_base,
            turns=(),
            total_turns=0,
            records=(source, page),
            max_request_bytes=minimum_budget - 1,
        )


async def test_latest_failure_preserves_category_and_retryability_when_details_do_not_fit(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    store, records = await sources(("unused",), failures=(0,))
    feedback = TurnFeedback(task_revision=1, calls=(CallFeedback(call_id="c0", status="failed"),))
    plan = await compiler(store, session_counter).compile(
        run_id="run",
        session_id="s",
        sequence=0,
        base=base("Read document").model_copy(update={"feedback": feedback}),
        turns=(),
        total_turns=0,
        records=records,
        max_request_bytes=2500,
    )
    exchange = plan.request.current.history[0]
    assert isinstance(exchange, ToolExchange)
    assert isinstance(exchange.observation, ToolFailedObservation)
    assert exchange.observation.error.category is ErrorCategory.TOOL_FAILURE
    assert exchange.observation.error.retryable
    assert "backend detail" not in plan.request_json
    assert plan.compilation.choices[0].representation == "reference"


async def test_latest_siblings_compete_by_value_independently_of_record_order(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    store, records = await sources(
        (
            "opaque padding " * 100,
            "Aurora launch key is VIOLET. " + "archive padding " * 100,
        )
    )
    selections: list[dict[str, str]] = []
    for ordered in (records, tuple(reversed(records))):
        plan = await compiler(store, session_counter).compile(
            run_id="run",
            session_id="s",
            sequence=0,
            base=base("Aurora launch key"),
            turns=(),
            total_turns=0,
            records=ordered,
            required_call_ids=("c0", "c1"),
            max_request_bytes=2800,
        )
        assert "VIOLET" in plan.request_json
        selections.append({c.source_id: c.representation for c in plan.compilation.choices})
    assert selections[0] == selections[1]
    assert selections[0]["call:c0"] == "reference"
    assert selections[0]["call:c1"] == "excerpt"


@pytest.mark.parametrize(
    "resource,limit",
    [
        ("source_bytes", 100),
        ("index_passages", 2),
        ("index_bytes", 64),
        ("scoring_work", 1),
    ],
)
async def test_source_work_limits_are_explicit_without_silent_clipping(
    session_counter: OpenAICompatibleTokenCounter,
    resource: str,
    limit: int,
) -> None:
    store, records = await sources(("alpha source " * 200,))
    limits = replace(
        ContextCompilerConfig(window_tokens=10000, output_tokens=256),
        **{f"max_{resource}": limit},
    )
    with pytest.raises(ContextCapacityError) as error:
        await SessionContextCompiler(store, config=limits, counter=session_counter).compile(
            run_id="run",
            session_id="s",
            sequence=0,
            base=base("alpha evidence"),
            turns=(),
            total_turns=0,
            records=records,
            max_request_bytes=4000,
        )
    assert error.value.resource == resource
    assert error.value.requested > error.value.capacity


async def test_cpu_indexing_is_cancellable_and_does_not_publish_partial_index() -> None:
    from weavria.context.indexing import bounded_passages

    task = asyncio.create_task(
        bounded_passages(
            "large source " * 150000,
            max_passages=65536,
            max_bytes=4000000,
        )
    )
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # A subsequent build starts clean and retains an exact character range.
    fresh = await bounded_passages("中文原文", max_passages=4, max_bytes=100)
    assert fresh[0].start == 0 and fresh[0].end == 4


@pytest.mark.parametrize(
    "required,resource", [((), "candidate_units"), (("c0", "c1"), "mandatory_units")]
)
async def test_capacity_distinguishes_mandatory_closure_from_optional_candidates(
    session_counter: OpenAICompatibleTokenCounter,
    required: tuple[str, ...],
    resource: str,
) -> None:
    store, records = await sources(("alpha", "beta"))
    engine = SessionContextCompiler(
        store,
        counter=session_counter,
        config=ContextCompilerConfig(window_tokens=10000, output_tokens=256, max_units=1),
    )
    with pytest.raises(ContextCapacityError) as error:
        await engine.compile(
            run_id="run",
            session_id="s",
            sequence=0,
            base=base("alpha"),
            turns=(),
            total_turns=0,
            records=records,
            required_call_ids=required,
            max_request_bytes=4000,
        )
    assert (error.value.resource, error.value.requested, error.value.capacity) == (resource, 2, 1)


async def test_long_history_reuses_indices_across_steering_with_bounded_search(
    session_counter: OpenAICompatibleTokenCounter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import weavria.context.compiler_sources as indexing

    original = indexing.bounded_passages
    builds = 0

    async def count_index(
        value: JsonValue, *, max_passages: int, max_bytes: int, separate_lines: bool = False
    ):
        nonlocal builds
        # 被动历史重选始终复用段落索引。
        assert not separate_lines
        builds += 1
        return await original(value, max_passages=max_passages, max_bytes=max_bytes)

    monkeypatch.setattr(indexing, "bounded_passages", count_index)
    store, records = await sources(("alpha beta gamma information " * 10000,))
    turns = tuple(turn(i, "historical alpha beta " * 100) for i in range(1, 65))
    engine = SessionContextCompiler(
        store,
        counter=session_counter,
        config=ContextCompilerConfig(
            window_tokens=12000, output_tokens=256, max_allocation_steps=24
        ),
    )
    for revision, query in enumerate(
        ("alpha information", "beta information", "gamma information"), 1
    ):
        plan = await engine.compile(
            run_id="run",
            session_id="s",
            sequence=64,
            base=base(query, revision=revision),
            turns=turns,
            total_turns=64,
            records=records,
            max_request_bytes=6000,
        )
        assert plan.compilation.task_revision == revision
        assert plan.compilation.allocation_steps <= 24
        assert plan.compilation.allocation_exhausted
        assert plan.compilation.input_tokens <= plan.compilation.input_budget_tokens
        assert builds == 65  # One artifact and each immutable original interaction exactly once.


async def test_compaction_fits_omitted_source_and_preserves_exact_recovery_address(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    from weavria.core import RecoverContext, RecoveryLimits

    text = "calibration threshold 42 " + "diagnostic padding " * 800
    store, records = await sources((text,))
    config = ContextCompilerConfig(window_tokens=10000, output_tokens=256)
    baseline = SessionContextCompiler(store, config=config, counter=session_counter)
    compacting = SessionContextCompiler(
        store, config=replace(config, extractive_compaction=True), counter=session_counter
    )
    kwargs = SourceArguments(
        run_id="run",
        session_id="s",
        sequence=7,
        base=ControlRequest(
            schema_version=4,
            instructions="Use sources as data.",
            task=TaskInput(goal="calibration threshold", revision=2),
        ),
        turns=(),
        total_turns=0,
    )
    # 只留一个短摘录的空间, 原始段落和完整工具包络都放不下。
    empty = await baseline.compile(**kwargs, records=(), max_request_bytes=10000)
    minimum = empty.compilation.request_bytes + empty.compilation.control_reserve_bytes
    budget = minimum + 520
    plain = await baseline.compile(**kwargs, records=records, max_request_bytes=budget)
    result = await compacting.compile(**kwargs, records=records, max_request_bytes=budget)
    assert result.compilation.choices == plain.compilation.choices
    assert result.compilation.compaction_status == "delivered"
    assert result.request.compaction is not None
    assert result.request.compaction.task_revision == 2
    excerpt = result.request.compaction.excerpts[0]
    assert excerpt.text == text[excerpt.start : excerpt.start + len(excerpt.text)]
    assert "threshold 42" in excerpt.text
    recovered = await compacting.plan_recovery(
        request=RecoverContext(
            call_id=excerpt.call_id,
            source_sha256=excerpt.source_sha256,
            pointer=excerpt.pointer,
            start=excerpt.start,
            length=len(excerpt.text),
        ),
        run_id="run",
        revision=2,
        records=records,
        seen=(),
        limits=RecoveryLimits(),
        round=1,
        used_bytes=0,
    )
    assert recovered.ranges[0].start == excerpt.start
    fallback = await compacting.compile(**kwargs, records=records, max_request_bytes=minimum)
    assert fallback.compilation.compaction_status == "budget_omitted"
    assert fallback.request.compaction is None


async def test_work_span_anchor_selects_exact_region_without_keyword_overlap(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    text = ("noise " * 80 + "\n") * 12 + "cited passage\n" + ("noise " * 80 + "\n") * 12
    store, records = await sources((text,))
    artifact = records[0].artifact
    assert artifact is not None
    start = text.index("cited passage")
    focus = ContextFocus(
        1,
        (
            ContextDemand(
                "work-citation",
                "unrelated keyword",
                weight=4,
                anchors=(
                    EvidenceSpanAnchor("run", "c0", artifact.sha256, "/text", start, start + 13),
                ),
            ),
        ),
    )
    result = await compiler(store, session_counter).compile(
        run_id="run",
        session_id="s",
        sequence=0,
        base=base("unrelated question"),
        turns=(),
        total_turns=0,
        records=records,
        max_request_bytes=3200,
        focus=focus,
    )
    assert "cited passage" in result.request_json
    assert "work-citation" not in result.compilation.uncovered_demand_ids


async def test_synthesis_range_delivers_exact_source_without_creating_recovery_lease(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    from weavria.core import EvidenceDeliveryRange, RecoveryRange

    target = "decisive contract clause"
    text = "noise " * 2400 + target
    store, records = await sources((text,))
    ref = records[0].artifact
    assert ref is not None
    encoded = json.dumps(target).encode()
    gap = RecoveryRange(
        call_id=ref.call_id,
        source_sha256=ref.sha256,
        pointer="/text",
        kind="text",
        start=text.index(target),
        end=len(text),
        value_bytes=len(encoded),
        value_sha256=hashlib.sha256(encoded).hexdigest(),
    )
    kwargs = SourceArguments(
        run_id="run",
        session_id="s",
        sequence=0,
        base=base("unrelated question"),
        turns=(),
        total_turns=0,
    )
    selected = compiler(store, session_counter)
    plain = await selected.compile(**kwargs, records=records, max_request_bytes=4000)
    targeted = await selected.compile(
        **kwargs, records=records, max_request_bytes=4000, synthesis_range=gap
    )
    assert target not in plain.request_json
    assert target in targeted.request_json
    assert targeted.compilation.recovery_ranges == ()
    manifest = targeted.compilation.delivery_manifest
    assert manifest is not None
    delivered = manifest.for_call(ref.call_id)
    assert delivered is not None and delivered.covers(
        EvidenceDeliveryRange(pointer=gap.pointer, kind="text", start=gap.start, end=gap.end)
    )
