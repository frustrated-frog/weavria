"""以真实 SQLite 修订和工具消费关系检查各分支,含回到原值的 ABA 路径。"""

import asyncio
from collections import Counter
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from examples import memory_work_correction as experiment
from examples.memory_work_correction import (
    ACCESS,
    AT,
    SCOPE,
    FixtureAccess,
    inspector,
    remember,
    trial,
)
from weavria.artifacts import InMemoryArtifactStore
from weavria.core import (
    CONTROL_FEEDBACK_BYTES,
    CompletionAccept,
    CompletionAssessment,
    CompletionNotice,
    CompletionRepair,
    ContextSelected,
    FinishAction,
    SessionRunEvent,
    TaskInput,
    TaskRevised,
    ToolCallAction,
    ToolRecord,
)
from weavria.harness import MemoryWorkPolicy
from weavria.memory import (
    MemoryAccess,
    MemoryAccessError,
    MemoryBatch,
    MemoryMutation,
    MemoryQuery,
    MemoryRetrievalSnapshot,
    SQLiteMemoryStore,
)
from weavria.models import OpenAICompatibleConfig, OpenAICompatibleTokenCounter
from weavria.runtime import CompletionContext, RunState, reduce_event
from weavria.sessions import SQLiteSessionStore
from weavria.tools import ToolExecutor, ToolRegistry

TASK = TaskInput(schema_version=2, goal="audit", json_object_fields=("preview",))
DOCS = {"amber.json": '{"name":"old"}', "birch.json": '{"name":"new"}'}


def policy(store: SQLiteMemoryStore, task: TaskInput = TASK) -> MemoryWorkPolicy:
    return MemoryWorkPolicy(
        store,
        scope=SCOPE,
        access=ACCESS,
        subject="deployment",
        valid_at=AT,
        task=task,
        producer=inspector(DOCS).descriptor,
    )


async def check(
    p: MemoryWorkPolicy,
    artifacts: InMemoryArtifactStore,
    records: tuple[ToolRecord, ...],
    output: str = '{"preview":"old"}',
    task: TaskInput = TASK,
) -> str:
    context = CompletionContext("run", task, FinishAction(output=output), records, artifacts)
    try:
        decision = await p.verify(context)
        if isinstance(decision, CompletionAccept):
            return decision.outcome
        assert isinstance(decision, CompletionRepair)
        return decision.guidance
    finally:
        context.close()


async def receipts(
    artifacts: InMemoryArtifactStore,
    p: MemoryWorkPolicy,
    key: str = "preview",
    suffix: str = "",
) -> tuple[ToolRecord, ToolRecord]:
    tools = ToolRegistry((p.read_tool(), inspector(DOCS)))
    exec_ = ToolExecutor("run", tools, artifacts, FixtureAccess(tools))
    root = await exec_.execute(
        ToolCallAction(
            tool_name="read_task_fact", call_id="root" + suffix, arguments={"predicate": key}
        ),
        max_duration=1,
    )
    assert root.artifact
    derived = await exec_.execute(
        ToolCallAction(
            tool_name="inspect_edition",
            call_id="derived" + suffix,
            arguments={"source": root.artifact.artifact_id},
        ),
        accepted_artifacts=(root.artifact,),
        max_duration=1,
    )
    assert derived.dependencies == (root.exchange.action.call_id,)
    return root, derived


@pytest.mark.parametrize(
    "operation", ["unrelated", "replace", "aba", "retract", "compete", "future"]
)
async def test_reuse_is_keyed_by_visible_version_and_actual_dependency(
    tmp_path: Path, operation: str
) -> None:
    artifacts = InMemoryArtifactStore()
    async with SQLiteMemoryStore(tmp_path / "mem") as store:
        await remember(store, "preview", "amber.json", 1)
        p = policy(store)
        rows = await receipts(artifacts, p)
        if operation == "unrelated":
            await remember(store, "stable", "birch.json", 1)
        elif operation in {"replace", "aba"}:
            await remember(store, "preview", "birch.json", 2, "preview-1")
            if operation == "aba":
                await remember(store, "preview", "amber.json", 3, "preview-2")
        elif operation == "retract":
            await store.commit(
                ACCESS,
                MemoryBatch(
                    batch_id="withdraw",
                    scope=SCOPE,
                    policy_version="fixture/1",
                    mutations=(
                        MemoryMutation(
                            operation="retract",
                            target_id="preview-1",
                            expected_revision=1,
                            source_ids=("preview-1",),
                            reason="withdrawn",
                        ),
                    ),
                ),
            )
        elif operation == "compete":
            await remember(store, "preview", "birch.json", 2)
        else:
            snap = await store.retrieval_snapshot(ACCESS, MemoryQuery(scope=SCOPE, valid_at=AT))
            later = snap.versions[0].assertion.model_copy(
                update={
                    "valid_from": AT.replace(year=2027),
                    "memory_id": "future",
                    "value": "birch.json",
                }
            )
            await store.commit(
                ACCESS,
                MemoryBatch(
                    batch_id="future",
                    scope=SCOPE,
                    policy_version="test/1",
                    mutations=(MemoryMutation(operation="add", assertion=later, reason="planned"),),
                ),
            )
    # 重启后以相同有效时间读取新的知识快照,旧 Run 的原件与调用依赖仍能独立复核。
    async with SQLiteMemoryStore(tmp_path / "mem") as reopened:
        verdict = await check(policy(reopened), artifacts, rows)
        if operation in {"unrelated", "future"}:
            assert verdict == "verified"
        elif operation in {"replace", "aba"}:
            assert "reread fact then recompute: preview" in verdict
        else:
            assert "missing fact" in verdict


async def test_equal_text_or_declared_argument_cannot_replace_an_actual_read(
    tmp_path: Path,
) -> None:
    artifacts = InMemoryArtifactStore()
    async with SQLiteMemoryStore(tmp_path / "mem") as store:
        await remember(store, "preview", "amber.json", 1)
        p = policy(store)
        root, result = await receipts(artifacts, p)
        assert await check(p, artifacts, (root, result)) == "verified"
        assert "compute from current fact" in await check(
            p, artifacts, (root, result.model_copy(update={"dependencies": ()}))
        )
        assert "copy existing result" in await check(
            p, artifacts, (root, result), '{"preview":"other"}'
        )
        assert "this task revision" in await check(
            p, artifacts, (root, result), task=TASK.model_copy(update={"revision": 2})
        )
        for raw in (
            '{"preview":"other","preview":"old"}',
            '{"preview":false}',
            '{"preview":"old","extra":"v"}',
            "[]",
        ):
            assert "exactly the requested text fields" in await check(
                p, artifacts, (root, result), raw
            )


async def test_sibling_corrected_during_repair_loses_its_previous_verification(
    tmp_path: Path,
) -> None:
    artifacts = InMemoryArtifactStore()
    task = TASK.model_copy(update={"json_object_fields": ("preview", "stable")})
    async with SQLiteMemoryStore(tmp_path / "mem") as store:
        for key in task.json_object_fields:
            await remember(store, key, "amber.json", 1)
        p = policy(store, task)
        rows = await receipts(artifacts, p, "preview", "-preview1")
        history = (*rows, *await receipts(artifacts, p, "stable", "-stable1"))
        await remember(store, "preview", "birch.json", 2, "preview-1")
        guidance = await check(p, artifacts, history, '{"preview":"old","stable":"old"}', task)
        assert guidance == "reread fact then recompute: preview. Reuse verified results for: stable"

        # 修补 preview 后,原本可以复用的 stable 又有了更正。即使旧答案中
        # stable 的值仍与它早先的回执完全一致,再次验收时也要交换两项的角色。
        history += await receipts(artifacts, p, "preview", "-preview2")
        await remember(store, "stable", "birch.json", 2, "stable-1")
        guidance = await check(p, artifacts, history, '{"preview":"new","stable":"old"}', task)
        assert guidance == "reread fact then recompute: stable. Reuse verified results for: preview"
        history += await receipts(artifacts, p, "stable", "-stable2")
        assert (
            await check(p, artifacts, history, '{"preview":"new","stable":"new"}', task)
            == "verified"
        )


async def test_different_results_for_one_source_require_resolution(tmp_path: Path) -> None:
    artifacts = InMemoryArtifactStore()
    async with SQLiteMemoryStore(tmp_path / "mem") as store:
        await remember(store, "preview", "amber.json", 1)
        p = policy(store)
        root, original = await receipts(artifacts, p)
        assert root.artifact
        # 模拟生产工具在同一个版本号下读取到了变化的外部材料。两份回执均已授权,
        # 但同一个来源派生出两种结果时不能把其中任一值当作可复用的定论。
        tools = ToolRegistry((inspector({**DOCS, "amber.json": '{"name":"surprise"}'}),))
        executor = ToolExecutor("run", tools, artifacts, FixtureAccess(tools))
        other = await executor.execute(
            ToolCallAction(
                tool_name="inspect_edition",
                call_id="second",
                arguments={"source": root.artifact.artifact_id},
            ),
            accepted_artifacts=(root.artifact,),
            max_duration=1,
        )
        assert other.dependencies == original.dependencies == ("root",)
        assert "resolve conflict" in await check(p, artifacts, (root, original, other))


async def test_scope_is_checked_and_external_read_cancellation_propagates() -> None:
    started = asyncio.Event()
    closed = asyncio.Event()

    class Slow:
        async def retrieval_snapshot(
            self, access: MemoryAccess, query: MemoryQuery
        ) -> MemoryRetrievalSnapshot:
            started.set()
            try:
                return await asyncio.Future[MemoryRetrievalSnapshot]()
            finally:
                closed.set()

    def make_policy(grant: MemoryAccess) -> MemoryWorkPolicy:
        return MemoryWorkPolicy(
            Slow(),
            scope=SCOPE,
            access=grant,
            subject="deployment",
            valid_at=AT,
            task=TASK,
            producer=inspector(DOCS).descriptor,
        )

    with pytest.raises(MemoryAccessError):
        make_policy(MemoryAccess(principal_id="no-grant"))
    p = make_policy(ACCESS)
    checking = asyncio.create_task(check(p, InMemoryArtifactStore(), ()))
    await asyncio.wait_for(started.wait(), 1)
    checking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await checking
    assert closed.is_set()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(check(p, InMemoryArtifactStore(), ()), 0.01)


@pytest.mark.parametrize("changed", ["preview", "stable"])
@pytest.mark.parametrize("restart", [False, True])
async def test_mid_run_correction_rechecks_the_right_branch(
    tmp_path: Path,
    changed: str,
    restart: bool,
    monkeypatch: pytest.MonkeyPatch,
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    # 默认测试使用本地确定性资料和微型 BPE,浅克隆也无需下载词表或访问旧提交。
    monkeypatch.setattr(
        experiment,
        "materials",
        lambda: {"amber.json": '{"name":"deepseek-flash"}', "birch.json": '{"name":"gpt-6-luna"}'},
    )

    def make_counter(
        config: OpenAICompatibleConfig, *, encoding: str
    ) -> OpenAICompatibleTokenCounter:
        return session_counter

    monkeypatch.setattr(experiment, "OpenAICompatibleTokenCounter", make_counter)
    row = await trial(tmp_path, changed, restart, None)
    assert row["correct"] and row["status"] == "completed"
    checks = TypeAdapter(list[str]).validate_python(row["checks"])
    computations = TypeAdapter(list[str]).validate_python(row["computations"])
    assert len(checks) == 2 and checks[-1] == "accept"
    other = "stable" if changed == "preview" else "preview"
    assert (
        checks[0] == f"reread fact then recompute: {changed}. Reuse verified results for: {other}"
    )
    assert computations.count(changed) == 2 and computations.count(other) == (2 if restart else 1)
    assert Counter(TypeAdapter(list[str]).validate_python(row["reads"])) == Counter(computations)

    if restart:
        return
    async with SQLiteSessionStore(tmp_path / "session-0") as store:
        events = await store.events("audit", limit=256)
    state: RunState | None = None
    carried = 0
    for row_event in events:
        if not isinstance(row_event.data, SessionRunEvent):
            continue
        e = row_event.data.event
        if state and state.reusable_call_ids and isinstance(e.data, ContextSelected):
            keep = f"inspect-{other}-2"
            assert state.reusable_call_ids == (keep,)
            assert {keep, f"fact-{other}-1"} <= set(e.data.selected_call_ids)
            revised = reduce_event(
                state,
                e.model_copy(
                    update={"data": TaskRevised(task=state.task.model_copy(update={"revision": 2}))}
                ),
            )
            assert not revised.reusable_call_ids
            carried += 1
        state = reduce_event(state, e)
    assert carried == 3 and state and not state.reusable_call_ids


def test_reusable_calls_require_read_evidence_and_a_versioned_bounded_notice() -> None:
    old = CompletionRepair(issue_codes=("bad",), guidance="correct")
    assert "reusable_call_ids" not in old.model_dump_json()
    with pytest.raises(ValidationError):
        CompletionRepair(issue_codes=("bad",), guidance="repair", reusable_call_ids=("old",))
    full = CompletionNotice(
        candidate_sha256="f" * 64,
        decision=CompletionRepair(
            schema_version=3,
            issue_codes=tuple(f"x{i}" + "a" * 30 for i in range(8)),
            guidance="x" * 256,
            reusable_call_ids=tuple(ch * 80 for ch in "abc"),
        ),
    )
    assert len(full.model_dump_json().encode()) <= CONTROL_FEEDBACK_BYTES
    for ids in [(), ("a", "a"), ("x" * 81,), ("a", "b", "c", "d")]:
        with pytest.raises(ValidationError):
            CompletionRepair(
                schema_version=3, issue_codes=("bad",), guidance="repair", reusable_call_ids=ids
            )
    pin = CompletionRepair(
        schema_version=3, issue_codes=("bad",), guidance="correct", reusable_call_ids=("ok",)
    )
    with pytest.raises(ValidationError, match="read by the completion policy"):
        CompletionAssessment(
            task_revision=1, policy_version="test", candidate_sha256="a" * 64, decision=pin
        )
