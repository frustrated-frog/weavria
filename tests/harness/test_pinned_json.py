"""通过真实工具回执、Artifact 与 CompletionContext 核验双源引用。"""

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from weavria.artifacts import ArtifactAccessError, ArtifactSnapshot, InMemoryArtifactStore
from weavria.core import (
    CompletionAccept,
    CompletionChecked,
    CompletionNotice,
    CompletionRepair,
    FinishAction,
    ModelTurn,
    SessionRequest,
    SessionRunEvent,
    TaskInput,
    ToolBatch,
    ToolCallAction,
    ToolRecord,
)
from weavria.harness import PinnedJsonFieldPolicy
from weavria.models import ModelCapabilities
from weavria.runtime import CompletionContext, RunLimits
from weavria.sessions import SessionEngine
from weavria.tools import ReadOnlyPolicy, ToolContext, ToolExecutor, ToolRegistry, TypedTool


class Input(BaseModel):
    path: str


class Document(Input):
    text: str
    sha256: str


TASK = TaskInput(goal="Quote the deployed threshold")
POLICY = PinnedJsonFieldPolicy(
    task=TASK,
    reader="read",
    reader_version="1",
    manifest_path="index",
    manifest_pointer="/current",
    field_pointer="/limit",
)


def document(path: str, text: str) -> Document:
    return Document(path=path, text=text, sha256=hashlib.sha256(text.encode()).hexdigest())


OLD = document("settings", '{"limit":3}')
CURRENT = document("settings", '{"other":{"limit":3}, "limit" : 4}')


def manifest(source: Document) -> Document:
    return document(
        "index", json.dumps({"current": {"path": source.path, "sha256": source.sha256}})
    )


def answer(source: Document = CURRENT, value: str = "4", quote: str = '"limit" : 4') -> str:
    # 直接拼接值的原始 JSON token, 让布尔量和高精度十进制也走真实响应解析。
    return (
        '{"value":'
        + value
        + ","
        + json.dumps(dict(source=source.path, sha256=source.sha256, quote=quote))[1:]
    )


def registry(replies: list[Document]) -> ToolRegistry:
    async def read(args: Input, ctx: ToolContext) -> Document:
        return replies.pop(0)

    return ToolRegistry(
        (
            TypedTool(
                name="read",
                version="1",
                description="Read an archive",
                input_type=Input,
                output_type=Document,
                execute=read,
            ),
        )
    )


def call(i: int, path: str) -> ToolCallAction:
    return ToolCallAction(call_id=f"r{i}", tool_name="read", arguments={"path": path})


async def records(
    store: InMemoryArtifactStore, docs: tuple[Document, ...]
) -> tuple[ToolRecord, ...]:
    executor = ToolExecutor("run", registry(list(docs)), store, ReadOnlyPolicy())
    return tuple(
        [await executor.execute(call(i, doc.path), max_duration=1) for i, doc in enumerate(docs)]
    )


async def check(
    docs: tuple[Document, ...], candidate: str, *, pointer: str = "/limit", task: TaskInput = TASK
) -> tuple[str, tuple[str, ...]]:
    store = InMemoryArtifactStore()
    ctx = CompletionContext(
        "run", task, FinishAction(output=candidate), await records(store, docs), store
    )
    try:
        decision = await POLICY.model_copy(update={"field_pointer": pointer}).verify(ctx)
        if isinstance(decision, CompletionAccept):
            return decision.outcome, ctx.evidence_call_ids
        assert isinstance(decision, CompletionRepair)
        return decision.issue_codes[0], ctx.evidence_call_ids
    finally:
        ctx.close()


@pytest.mark.parametrize(
    ("docs", "candidate", "code"),
    [
        ((manifest(CURRENT), OLD, CURRENT), answer(), "verified"),
        ((CURRENT, manifest(CURRENT), OLD, manifest(CURRENT)), answer(), "verified"),
        ((manifest(OLD), CURRENT, OLD), answer(OLD, "3", '"limit":3'), "verified"),
        (
            (manifest(CURRENT), CURRENT, OLD),
            answer(OLD, "3", '"limit":3'),
            "citation_wrong_edition",
        ),
        (
            (manifest(CURRENT), CURRENT, OLD),
            answer(CURRENT, "3", '"limit":3'),
            "citation_value_mismatch",
        ),
        (
            (manifest(CURRENT), CURRENT, OLD),
            answer(CURRENT, "4", '"limit":3'),
            "citation_quote_mismatch",
        ),
        ((manifest(CURRENT), OLD), answer(), "citation_source_missing"),
        ((manifest(CURRENT),), answer(), "citation_source_missing"),
        ((CURRENT, OLD), answer(), "citation_manifest_missing"),
        ((manifest(CURRENT), manifest(OLD), OLD, CURRENT), answer(), "citation_manifest_conflict"),
        ((manifest(OLD), manifest(CURRENT), OLD, CURRENT), answer(), "citation_manifest_conflict"),
        (
            (document("index", '{"current":{},"current":{}}'), CURRENT),
            answer(),
            "citation_manifest_invalid",
        ),
        (
            (manifest(CURRENT), CURRENT.model_copy(update={"sha256": "0" * 64})),
            answer(),
            "citation_reader_mismatch",
        ),
        ((manifest(CURRENT), CURRENT), answer()[:-1] + ',"value":4}', "citation_shape"),
    ],
)
async def test_version_and_verbatim_field_must_have_one_joined_proof(
    docs: tuple[Document, ...], candidate: str, code: str
) -> None:
    verdict, reads = await check(docs, candidate)
    assert verdict == code
    if code == "citation_wrong_edition":
        assert reads == ("r0",)  # 错误版自证不能把正文加入此候选的有效来源链。
    if code == "verified":
        assert len(reads) == len(docs)


@pytest.mark.parametrize(
    ("body", "pointer", "raw", "quote", "expected"),
    [
        ('{"a/b":[{},{"~k" : "\\u6587"}]}', "/a~1b/1/~0k", '"文"', '"~k" : "\\u6587"', "verified"),
        ('{"else":{"x":1},"here":{"x" : 1}}', "/here/x", "1", '"x":1', "citation_quote_mismatch"),
        ('{"arr":[1,true,null]}', "/arr/1", "1", "true", "citation_value_mismatch"),
        ('{"arr":[1,true,null]}', "/arr/2", "null", "null", "verified"),
        ('{"arr":[0]}', "/arr/00", "0", "0", "citation_field_missing"),
        (
            '{"a":1.00000000000000000010}',
            "/a",
            "1.00000000000000000011",
            '"a":1.00000000000000000010',
            "citation_value_mismatch",
        ),
        ('{"a":1e-3}', "/a", "0.001", '"a":1e-3', "verified"),
        ('{"a":1,"later":{"x":0,"x":0}}', "/a", "1", '"a":1', "citation_field_missing"),
        ('{"a":1}junk', "/a", "1", '"a":1', "citation_field_missing"),
    ],
)
async def test_quote_must_start_at_selected_member_in_original_encoding(
    body: str, pointer: str, raw: str, quote: str, expected: str
) -> None:
    doc = document("settings", body)
    assert (await check((manifest(doc), doc), answer(doc, raw, quote), pointer=pointer))[
        0
    ] == expected


async def test_changed_task_and_source_budget_fail_closed() -> None:
    assert await check(
        (manifest(CURRENT), CURRENT), answer(), task=TASK.model_copy(update={"revision": 2})
    ) == ("citation_task_changed", ())
    assert (await check((manifest(CURRENT),) * 64 + (CURRENT,), answer()))[0] == "citation_budget"
    for path in ("invalid", "/bad~2escape", "/a" * 33):
        with pytest.raises(ValidationError):
            PinnedJsonFieldPolicy.model_validate(POLICY.model_dump() | {"field_pointer": path})


async def test_oversized_evidence_and_candidate_fail_before_body_access() -> None:
    large = document("settings", '{"limit":4,"note":"' + "a" * (1024 * 1024) + '"}')
    assert await check((manifest(large), large), answer(large)) == ("citation_budget", ("r0",))
    assert await check((manifest(CURRENT), CURRENT), answer() + " " * 65536) == (
        "citation_shape",
        (),
    )


async def test_pending_tool_result_cannot_supply_a_final_original() -> None:
    store = InMemoryArtifactStore()
    manifest_record, original = await records(store, (manifest(CURRENT), CURRENT))
    # 运行中的长任务也有成功回执。哪怕进度快照恰好具备全部正文字段,仍不能作为最终原件。
    pending = ToolRecord.model_validate(
        original.model_dump()
        | dict(schema_version=3, feedback_delivery="complete", poll_after_seconds=1.0)
    )
    ctx = CompletionContext(
        "run", TASK, FinishAction(output=answer()), (manifest_record, pending), store
    )
    try:
        decision = await POLICY.verify(ctx)
        assert isinstance(decision, CompletionRepair) and decision.issue_codes == (
            "citation_source_missing",
        )
        assert ctx.evidence_call_ids == ("r0",)
    finally:
        ctx.close()


@pytest.mark.parametrize("interruption", ["cancel", "timeout"])
async def test_interrupted_storage_read_cleans_up_without_recording_evidence(
    interruption: str,
) -> None:
    started = asyncio.Event()
    cleaned = asyncio.Event()

    class SlowStore(InMemoryArtifactStore):
        async def get(self, run_id: str, artifact_id: str) -> ArtifactSnapshot:
            started.set()
            try:
                await asyncio.Future[None]()
            finally:
                cleaned.set()
            return await super().get(run_id, artifact_id)

    store = SlowStore()
    ctx = CompletionContext(
        "run",
        TASK,
        FinishAction(output=answer()),
        await records(store, (manifest(CURRENT), CURRENT)),
        store,
    )
    pending = asyncio.create_task(POLICY.verify(ctx))
    try:
        await asyncio.wait_for(started.wait(), 1)
        if interruption == "cancel":
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(pending, timeout=0.01)
        assert cleaned.is_set() and not ctx.evidence_call_ids
    finally:
        ctx.close()
    with pytest.raises(ArtifactAccessError):
        await POLICY.verify(ctx)


async def test_storage_cannot_substitute_another_accepted_receipt() -> None:
    class SwappedStore(InMemoryArtifactStore):
        replacement: str | None = None

        async def get(self, run_id: str, artifact_id: str) -> ArtifactSnapshot:
            return await super().get(run_id, self.replacement or artifact_id)

    store = SwappedStore()
    read = await records(store, (manifest(CURRENT), CURRENT))
    assert read[1].artifact
    store.replacement = read[1].artifact.artifact_id
    ctx = CompletionContext("run", TASK, FinishAction(output=answer()), read, store)
    try:
        with pytest.raises(ArtifactAccessError):
            await POLICY.verify(ctx)
        assert not ctx.evidence_call_ids
    finally:
        ctx.close()


@pytest.mark.parametrize("setting", [{"reader": "mirror"}, {"reader_version": "2"}])
async def test_other_reader_contract_cannot_attest_the_manifest(setting: dict[str, str]) -> None:
    store = InMemoryArtifactStore()
    read = await records(store, (manifest(CURRENT), CURRENT))
    ctx = CompletionContext("run", TASK, FinishAction(output=answer()), read, store)
    try:
        decision = await POLICY.model_copy(update=setting).verify(ctx)
        assert isinstance(decision, CompletionRepair)
        assert decision.issue_codes == ("citation_manifest_missing",) and not ctx.evidence_call_ids
    finally:
        ctx.close()


async def test_finish_repair_reuses_both_receipts_within_call_budget(tmp_path: Path) -> None:
    class Model:
        capabilities = ModelCapabilities(True, True)
        requests = 0

        async def generate_session(self, request: SessionRequest) -> ModelTurn:
            self.requests += 1
            if self.requests <= 3:
                return ModelTurn(
                    decision=ToolBatch(
                        calls=(call(self.requests, "index" if self.requests == 1 else "settings"),)
                    )
                )
            if self.requests == 4:
                return ModelTurn(decision=FinishAction(output=answer(OLD, "3", '"limit":3')))
            notice = request.current.control
            assert isinstance(notice, CompletionNotice) and notice.decision.issue_codes == (
                "citation_wrong_edition",
            )
            return ModelTurn(decision=FinishAction(output=answer()))

    model = Model()
    async with SessionEngine(
        tmp_path / "db",
        model=model,
        tools=registry([manifest(CURRENT), OLD, CURRENT]),
        completion=POLICY,
        limits=RunLimits(max_tool_calls=3, max_model_calls=5),
    ) as engine:
        await engine.create("audit")
        run = await engine.send("audit", TASK.goal)
        assert run.report.output == answer() and model.requests == 5
        checks = [
            e.data.event.data.assessment
            for e in await engine.store.events("audit")
            if isinstance(e.data, SessionRunEvent)
            and isinstance(e.data.event.data, CompletionChecked)
        ]
        assert [c.evidence_call_ids for c in checks] == [("r1",), ("r1", "r2", "r3")]
