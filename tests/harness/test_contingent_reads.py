"""两次调用的条件读取策略,用 SQLite 中实际提交的回执和模型视图验证。"""

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from examples import opening_source_reads as demo
from weavria.core import (
    ErrorCategory,
    RunStarted,
    SessionContextCompiled,
    SessionRunEvent,
    SessionSemanticCommitted,
    ToolFailedObservation,
    ToolRecorded,
)
from weavria.harness import OpeningReadPlanner, TaskModelViewProjector
from weavria.models import OpenAICompatibleTokenCounter
from weavria.runtime import RunLimits
from weavria.sessions import SQLiteSessionStore
from weavria.tools import ToolFault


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
