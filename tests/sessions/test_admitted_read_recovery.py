"""新进程从未启动的只读批次继续, 同时核对语义账本、实际正文与最终发布。"""

import sqlite3
from pathlib import Path

import pytest

from examples.admitted_read_recovery import (
    FILES,
    ExecutionModel,
    assemble,
    interrupt,
    offline_finish,
    run_arm,
)
from examples.m1_corpus import SnapshotCorpus
from examples.revision_delivery import edition_scenario
from weavria.sessions import SessionConflictError


@pytest.mark.parametrize("batch", [1, 3])
async def test_admitted_reads_continue_in_place_without_reinterpreting_the_turn(
    tmp_path: Path, batch: int
) -> None:
    control = await run_arm(tmp_path / "continuous.db", offline_finish())
    path = tmp_path / "interrupted.db"
    await interrupt(path, batch)
    resumed = await run_arm(path, offline_finish(), resume_after=batch)
    assert resumed.same_run
    assert control.acquired_final == resumed.acquired_final == (True, True)
    assert resumed.acquired_before_resume == ((False, False) if batch == 1 else (True, False))
    assert resumed.prior_receipts == (0 if batch == 1 else 3)
    assert resumed.prior_receipts_preserved
    assert control.backend_reads == FILES
    assert resumed.backend_reads == (FILES if batch == 1 else (FILES[1],))
    assert (
        control.starts
        == resumed.starts
        == ("search_snapshot-0", "search_snapshot-1", "read_document-0", "read_document-1")
    )
    assert control.model_calls_total == resumed.model_calls_total == 4
    assert resumed.model_calls_this_process == 4 - batch
    # 对比模型真正看见的原文。即使模型固定返回正确候选, 缺失历史材料也应检出。
    assert control.originals_at_finish == resumed.originals_at_finish == FILES
    assert resumed.output == control.output
    assert resumed.delivery_errors == control.delivery_errors == []
    assert resumed.source_errors == control.source_errors == []


async def test_unstarted_batch_requires_its_original_request_before_first_dispatch(
    tmp_path: Path,
) -> None:
    path = tmp_path / "changed.db"
    await interrupt(path, 3)
    with sqlite3.connect(path) as conn:
        conn.execute("""UPDATE request_views
            SET data=json_set(data,'$.current.instructions','changed')
            WHERE model_call=(SELECT MAX(model_call) FROM request_views)""")
    corpus = SnapshotCorpus(edition_scenario().task.documents(False))
    model = ExecutionModel(offline_finish(), accepted_turns=3)
    async with assemble(path, corpus, model) as harness:
        (old,) = await harness.sessions.store.history("review")
        with pytest.raises(SessionConflictError, match="resume_request_changed"):
            await harness.resume("review", old.run_id)
        assert model.calls == 0 and not corpus.reads
