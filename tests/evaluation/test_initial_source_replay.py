"""固定一次被退回的真实首版, 在完整 Harness 入口同时验证放行和拒绝。"""

from pathlib import Path

import pytest
from pydantic import BaseModel, JsonValue

from examples import upgrade_review
from examples.m1_corpus import SnapshotCorpus
from examples.revision_delivery import SNAPSHOT_ROUTES, edition_scenario
from examples.snapshot_catalogue_evidence import SnapshotCatalogueEvidence
from weavria.context import ContextCompilerConfig
from weavria.core import (
    FinishAction,
    ModelResponse,
    ModelTurn,
    SessionSemanticCommitted,
    ToolBatch,
    ToolCallAction,
)
from weavria.harness import (
    AgentHarness,
    ModelTaskInterpreter,
    TaskSpecification,
    TaskUnderstandingEngine,
    load_need_ledger,
)
from weavria.models import (
    FakeModelProvider,
    FakeSessionProvider,
    OpenAICompatibleConfig,
    OpenAICompatibleTokenCounter,
)
from weavria.runtime import RunLimits


class FrozenCandidate(BaseModel):
    specification: TaskSpecification
    batches: tuple[ToolBatch, ...]
    artifact_digests: dict[str, str]
    candidate: FinishAction
    candidate_digest: str


@pytest.mark.parametrize(
    ("linked", "omit", "complete"),
    [
        (False, None, (False, False, False)),
        (True, None, (True, True, True)),
        (True, "release.txt", (False, False, True)),
        (True, "test-register.csv", (True, True, False)),
    ],
)
async def test_first_candidate_requires_each_located_body(
    tmp_path: Path, linked: bool, omit: str | None, complete: tuple[bool, ...]
) -> None:
    frozen = FrozenCandidate.model_validate_json(
        (Path(__file__).parents[1] / "fixtures/initial_source_rejection.json").read_bytes()
    )
    task = edition_scenario().task
    docs = task.documents(False)
    # 原声明记录了要回答的三个问题。反事实只补上每项的读取器与查询。
    # 查询沿用存档中的搜索词, 这样可固定后续动作和每一份回执的内容摘要。
    plain = frozen.specification.model_dump(mode="json", exclude_unset=True)
    needs = frozen.specification.information_needs
    corrected: list[JsonValue] = [
        {
            **n.model_dump(mode="json", exclude_unset=True),
            "located_source": {"reader": "read_document", "query": query},
        }
        for n, query in zip(needs, ("release", "release", "test-register"), strict=True)
    ]
    corrected_spec: dict[str, JsonValue] = {**plain, "information_needs": corrected}
    provider = FakeModelProvider(
        tuple(
            ModelResponse(
                action=ToolCallAction(
                    call_id=f"spec-{i}", tool_name="declare_task_specification", arguments=args
                )
            )
            for i, args in enumerate((plain, corrected_spec))
        )
    )
    turns: list[ModelTurn] = []
    retained: set[str] = set()
    for batch in frozen.batches:
        calls = tuple(c for c in batch.calls if omit is None or c.arguments.get("path") != omit)
        if calls:
            turns.append(ModelTurn(decision=ToolBatch(calls=calls)))
            retained.update(c.call_id for c in calls)
    turns.append(ModelTurn(decision=frozen.candidate))
    db = tmp_path / "review.db"
    async with AgentHarness(
        db,
        model=FakeSessionProvider(tuple(turns)),
        tools=SnapshotCorpus(docs).registry(documents=True),
        context=ContextCompilerConfig(window_tokens=32768, output_tokens=4096, safety_tokens=1024),
        token_counter=OpenAICompatibleTokenCounter(
            OpenAICompatibleConfig(model="test", max_request_bytes=96000), encoding="cl100k_base"
        ),
        understanding=TaskUnderstandingEngine(
            ModelTaskInterpreter(provider), located_reads=SNAPSHOT_ROUTES if linked else ()
        ),
        evidence_extractors=(SnapshotCatalogueEvidence(docs),),
        limits=RunLimits(max_request_bytes=96000, max_completion_repairs=0),
    ) as agent:
        await agent.create("review")
        result = await agent.send("review", task.initial, input_id="original")
        store = agent.sessions.store
        records = await store.run_records("review", result.session.run_id)
        assert {r.exchange.action.call_id: r.artifact.sha256 for r in records if r.artifact} == {
            k: v for k, v in frozen.artifact_digests.items() if k in retained
        }
        ledger = next(
            load_need_ledger(e.data.snapshot.need_ledger)
            for e in reversed(await store.events("review"))
            if isinstance(e.data, SessionSemanticCommitted)
        )
        assert tuple(s.acquisition_complete for s in ledger.states) == complete
        if not linked:
            assert all(s.missing_fields == ("/text", "$scope") for s in ledger.states)
        else:
            assert all(
                s.missing_fields == (("/text",) if not done else ())
                for s, done in zip(ledger.states, complete, strict=True)
            )

    assert len(provider.requests) == (2 if linked else 1)
    trace = upgrade_review.replay(db, task)["original"]
    (check,) = trace.completion_checks
    assert check["candidate_sha256"] == frozen.candidate_digest
    assert check["candidate_errors"] == []
    assert check["candidate_source_errors"] == ([f"missing_current_edition:{omit}"] if omit else [])
    assert check["decision"] == ("accept" if all(complete) else "repair")
    assert check["issues"] == ([] if all(complete) else ["missing_evidence"])
    # 固定在第一次 Finish 裁决。拒绝后立即耗尽人为设为零的纠错预算。
    assert trace.status == ("completed" if all(complete) else "budget_exhausted")
