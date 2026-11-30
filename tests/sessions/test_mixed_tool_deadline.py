from pathlib import Path

import pytest

from examples import mixed_tool_deadline
from weavria.core import FinalizationStarted, SessionRunEvent, SessionSemanticCommitted, TurnSettled
from weavria.sessions import SQLiteSessionStore


async def test_reopened_session_committed_the_last_batch_before_limited_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        mixed_tool_deadline, "manifest_bytes", lambda: b'[project]\nversion="0.0.0"'
    )
    path = tmp_path / "audit.sqlite"
    row = await mixed_tool_deadline.trial(path, "version", None)
    assert row["correct"] and row["outcome"] == "unverifiable"
    assert row["sources"] == ["local", "mirror"] and row["skipped"] == [
        ("archive", "exploration_deadline")
    ]
    async with SQLiteSessionStore(path) as store:
        events = await store.events("audit", limit=256)
    # 关闭再打开数据库。工具结算与开始收尾之间必须已经提交过新的证据账本。
    settled = next(
        i
        for i, e in enumerate(events)
        if isinstance(e.data, SessionRunEvent) and isinstance(e.data.event.data, TurnSettled)
    )
    synthesis = next(
        i
        for i, e in enumerate(events)
        if isinstance(e.data, SessionRunEvent)
        and isinstance(e.data.event.data, FinalizationStarted)
    )
    assert any(
        isinstance(e.data, SessionSemanticCommitted) for e in events[settled + 1 : synthesis]
    )
