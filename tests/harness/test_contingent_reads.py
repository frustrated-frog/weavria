"""两次调用的条件读取策略,用 SQLite 中实际提交的回执和模型视图验证。"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from examples import opening_source_reads as demo
from weavria.core import (
    CompletionDecision,
    CompletionRepair,
    ErrorCategory,
    FinishAction,
    ModelResponse,
    ModelTurn,
    RunStarted,
    SessionContextCompiled,
    SessionRunEvent,
    SessionSemanticCommitted,
    TaskInput,
    ToolBatch,
    ToolCallAction,
    ToolFailedObservation,
    ToolRecorded,
)
from weavria.harness import (
    CapabilityNeed,
    CompletionCriterion,
    InformationNeed,
    ModelTaskInterpreter,
    OpeningReadPlanner,
    TaskModelViewProjector,
    TaskSpecification,
    TaskUnderstandingEngine,
)
from weavria.models import FakeModelProvider, FakeSessionProvider, OpenAICompatibleTokenCounter
from weavria.runtime import RunLimits
from weavria.sessions import SQLiteSessionStore
from weavria.tools import ToolContext, ToolFault, ToolRegistry, TypedTool


@pytest.fixture
def files(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        "pyproject.toml": b'[project]\nversion="0.0.0"\nrequires-python=">=3.12"',
        "uv.lock": b'revision=3\nrequires-python=">=3.12"',
        ".python-version": b"3.12",
    }
    monkeypatch.setattr(demo, "blob", values.__getitem__)


@pytest.mark.parametrize(
    ("scenario", "second", "possible", "delivered"),
    (
        ("healthy", "read_lock", 1, 3),
        ("reader_fault", "read_project_copy", 2, 2),
        ("source_outage", "read_lock", 1, 1),
    ),
)
async def test_settled_receipt_changes_the_last_read_and_replays(
    scenario: demo.ReadScenario,
    second: str,
    possible: int,
    delivered: int,
    files: None,
    tmp_path: Path,
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    path = tmp_path / "audit.db"
    actual = await demo.trial(
        path, "release", "planned", None, counter=session_counter, scenario=scenario
    )
    assert actual["status"] == "completed" and actual["reads"] == ["read_project", second]
    assert actual["visible_fields"] == actual["delivered_fields"] == delivered
    expected = {"tool": second, "remaining_tool_calls": 1, "potential_field_count": possible}
    assert actual["hints"] == [["read_project"], None, None]
    assert actual["last_read_hints"] == [None, expected, None]

    # 重开数据库,按第二次决策的实际凭证寻找语义快照,只传当时已经接受的首份回执。
    async with SQLiteSessionStore(path) as store:
        rows = await store.events("audit", limit=256)
    receipt = next(
        e.data.compilation.task_model_view
        for e in rows
        if isinstance(e.data, SessionContextCompiled) and e.data.model_call == 2
    )
    assert receipt
    snapshot = next(
        e.data.snapshot
        for e in rows
        if isinstance(e.data, SessionSemanticCommitted)
        and e.data.snapshot.version == receipt.source.version
    )
    facts = [e.data.event.data for e in rows if isinstance(e.data, SessionRunEvent)]
    task = next(f.task for f in facts if isinstance(f, RunStarted))
    first = next(f.record for f in facts if isinstance(f, ToolRecorded))
    projector = TaskModelViewProjector(
        opening_reads=OpeningReadPlanner(demo.registry(scenario), max_reads=2, contingent=True)
    )
    base = projector.project(
        task, snapshot, phase="decision", max_instruction_bytes=receipt.max_instruction_bytes
    )
    rebuilt = projector.after_settled_read(base, task, snapshot, first)
    assert hashlib.sha256(rebuilt.model_dump_json().encode()).hexdigest() == receipt.view_sha256
    assert base.definition_sha256 == rebuilt.definition_sha256
    assert base.max_progress_bytes == rebuilt.max_progress_bytes
    assert "suggested_last_read" not in base.progress
    synthesis = projector.project(
        task, snapshot, phase="synthesis", max_instruction_bytes=receipt.max_instruction_bytes
    )
    assert projector.after_settled_read(synthesis, task, snapshot, first) == synthesis
    assert (
        projector.after_settled_read(
            base, task, snapshot, first.model_copy(update={"authorization": None})
        )
        == base
    )
    if isinstance(first.exchange.observation, ToolFailedObservation):
        observation = first.exchange.observation
        changed = observation.model_copy(
            update={
                "error": observation.error.model_copy(update={"category": ErrorCategory.TIMEOUT})
            }
        )
        mismatch = first.model_copy(
            update={"exchange": first.exchange.model_copy(update={"observation": changed})}
        )
        assert projector.after_settled_read(base, task, snapshot, mismatch) == base


@pytest.mark.parametrize(
    ("reason", "hint"),
    ((ErrorCategory.TIMEOUT, "read_project_copy"), (ErrorCategory.POLICY_DENIED, None)),
)
async def test_failure_categories_bound_the_advice(
    reason: ErrorCategory,
    hint: str | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    def unavailable(name: str) -> bytes:
        if name == "uv.lock":
            return b'revision=3\nrequires-python=">=3.12"'
        raise ToolFault(reason, "read unavailable")

    monkeypatch.setattr(demo, "blob", unavailable)
    actual = await demo.trial(
        tmp_path / "fault.db",
        "release",
        "planned",
        None,
        counter=session_counter,
        scenario="healthy",
    )
    expected = (
        {"tool": hint, "remaining_tool_calls": 1, "potential_field_count": 2} if hint else None
    )
    # 两次均超时后没有可供合成的材料,Runtime 可直接结束。
    assert actual["last_read_hints"] == ([None, expected] if hint else [None, None, None])
    assert actual["errors"] == [reason.value, reason.value if hint else None]


async def test_one_exploration_turn_preserves_the_full_pair(
    tmp_path: Path,
    files: None,
    session_counter: OpenAICompatibleTokenCounter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 只剩一次探索和一次合成。即使有备用来源,拆批也会错过锁文件。
    def limited(**kwargs: int) -> RunLimits:
        return replace(RunLimits(**kwargs), max_model_calls=2)

    monkeypatch.setattr(demo, "RunLimits", limited)
    actual = await demo.trial(
        tmp_path / "tight.db",
        "release",
        "planned",
        None,
        counter=session_counter,
        scenario="healthy",
    )
    assert actual["hints"] == [["read_lock", "read_project"], None]
    assert actual["last_read_hints"] == [None, None]
    assert actual["delivered_fields"] == 3 and actual["model_turns"] == 2


@pytest.mark.parametrize(
    ("priority", "second", "hint", "published"),
    (
        ("legacy", "read_project_copy", "read_project_copy", True),
        ("required", "read_project_copy", "read_lock", False),
        ("required", "read_lock", "read_lock", True),
        ("coverage", "read_project_copy", "read_project_copy", True),
    ),
)
async def test_priority_drives_last_slot_and_independently_checks_publication(
    priority: demo.SourcePriority,
    second: str,
    hint: str,
    published: bool,
    files: None,
    tmp_path: Path,
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    # 首读固定失败。模型可以忽略建议,再交付同一个猜中全部字段的候选。
    # 此时用 SQLite 已接受的 completion_checked 决定是否真的发布。
    candidate = ModelTurn(decision=FinishAction(output=json.dumps(demo.CASES["release"])))
    model = FakeSessionProvider(
        (
            ModelTurn(
                decision=ToolBatch(
                    calls=(ToolCallAction(call_id="second", tool_name=second, arguments={}),)
                )
            ),
            candidate,
            candidate,
            candidate,
        )
    )
    actual = await demo.trial(
        tmp_path / "priority.db",
        "release",
        "planned",
        model,
        counter=session_counter,
        scenario="reader_fault",
        source_priority=priority,
    )
    assert actual["reads"] == ["read_project", second]
    hints = actual["last_read_hints"]
    assert isinstance(hints, list) and hints[1]["tool"] == hint
    assert (actual["status"] == "completed") is published
    assert actual["visible_fields"] == (2 if second == "read_project_copy" else 1)
    checks = actual["checks"]
    assert isinstance(checks, list) and checks
    if published:
        assert actual["delivered_fields"] == actual["visible_fields"]
    else:
        assert actual["delivered_fields"] == 0
        decisions = TypeAdapter(tuple[CompletionDecision, ...]).validate_json(json.dumps(checks))
        assert all(
            isinstance(c, CompletionRepair) and "required_read_unverified" in c.issue_codes
            for c in decisions
        )


async def test_required_read_quote_must_come_from_current_user_input() -> None:
    quote = "Always check the lock file, including for partial delivery."
    required = CompletionCriterion(
        schema_version=2, kind="required_read", description=quote, capability="read_lock"
    )
    spec = TaskSpecification(
        route="execute",
        intent="read",
        goal="Verify the lock revision",
        information_needs=(
            InformationNeed(
                description="revision",
                source="external",
                required_fields=("/lock_revision",),
                capability_names=("read_lock",),
            ),
        ),
        capability_needs=(
            CapabilityNeed(name="read_lock", purpose="inspect revision", necessity="required"),
        ),
        completion_criteria=(
            required,
            CompletionCriterion(kind="response", description="Report revision"),
        ),
    )
    # 即使解释器给了合理的释义,也不能把模型自己的话升级为严格的来源义务。
    invalid = required.model_copy(update={"description": "Reading the lock file is mandatory."})
    bad = spec.model_copy(update={"completion_criteria": (invalid, spec.completion_criteria[1])})
    model = FakeModelProvider(
        tuple(
            ModelResponse(
                action=ToolCallAction(
                    call_id="declare",
                    tool_name="declare_task_specification",
                    arguments=s.model_dump(mode="json"),
                )
            )
            for s in (bad, spec)
        )
    )
    prepared = await TaskUnderstandingEngine(ModelTaskInterpreter(model)).prepare(
        input_id="source-check",
        task=TaskInput(goal="Verify the revision", constraints=(quote,)),
        history=(),
        tools=demo.registry("healthy"),
    )
    assert len(model.requests) == 2
    (obligation,) = (o for o in prepared.record.frame.obligations if o.required_read)
    assert obligation.capability_name == "read_lock" and obligation.need_ids
    assert obligation.schema_version == 2
    assert all(
        "required_read" not in o.model_dump()
        for o in prepared.record.frame.obligations
        if not o.required_read
    )


async def test_equal_value_from_another_source_preserves_the_last_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, session_counter: OpenAICompatibleTokenCounter
) -> None:
    # 镜像的值恰好与权威来源相同,所有字段已有值,仍须为指定来源保留决策机会。
    async def lock(_: demo.Empty, context: ToolContext) -> demo.Lock:
        return demo.Lock(lock_revision="3", locked_python=">=3.12")

    tools = ToolRegistry(
        tuple(
            TypedTool(
                name=name,
                version="1",
                description="Read lock revision",
                input_type=demo.Empty,
                output_type=demo.Lock,
                execute=lock,
                feedback_delivery="complete",
                feedback_bound_version="tiny/1",
                feedback_data_bound=lambda args, bounds: 128,
            )
            for name in ("read_mirror", "read_lock")
        )
    )

    def registry(scenario: demo.ReadScenario | None = None) -> ToolRegistry:
        return tools

    monkeypatch.setattr(demo, "registry", registry)
    monkeypatch.setitem(demo.CASES, "release", {"lock_revision": "3"})
    turns = tuple(
        ModelTurn(
            decision=ToolBatch(
                calls=(ToolCallAction(call_id=f"read-{name}", tool_name=name, arguments={}),)
            )
        )
        for name in ("read_mirror", "read_lock")
    )
    provider = FakeSessionProvider(
        (*turns, ModelTurn(decision=FinishAction(output='{"lock_revision":"3"}')))
    )
    actual = await demo.trial(
        tmp_path / "mirror.db",
        "release",
        "planned",
        provider,
        counter=session_counter,
        scenario="healthy",
        free_opening=True,
        source_priority="required",
    )
    assert actual["last_read_hints"] == [
        None,
        {"tool": "read_lock", "remaining_tool_calls": 1, "potential_field_count": 0},
        None,
    ]
    assert actual["reads"] == ["read_mirror", "read_lock"] and actual["delivered_fields"] == 1
