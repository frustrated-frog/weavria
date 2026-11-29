"""固定归档取证前缀, 对照正常交付和读取获准后真实退出的交付。"""

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from examples.inventory_atp import read_digest
from examples.m1_corpus import SnapshotCorpus
from examples.m1_harness import load_dataset
from examples.revision_delivery import SNAPSHOT_ROUTES, edition_scenario
from examples.snapshot_catalogue_evidence import SnapshotCatalogueEvidence
from examples.source_specification_repair import DATA, Case
from examples.upgrade_review import replay
from weavria.context import ContextBuildError, ContextCompilerConfig, validate_recovery_view
from weavria.core import (
    BatchAdmitted,
    ControlEvent,
    FinishAction,
    ModelResponse,
    ModelStarted,
    ModelTurn,
    RecoveryRange,
    SessionEvent,
    SessionRequest,
    SessionRunEvent,
    SessionSemanticCommitted,
    ToolBatch,
    ToolCallAction,
    ToolStarted,
)
from weavria.harness import AgentHarness, HarnessConfig, HarnessEvidence, load_need_ledger
from weavria.models import (
    FakeModelProvider,
    FakeSessionProvider,
    ModelCapabilities,
    OpenAICompatibleTokenCounter,
    SessionModelProvider,
)
from weavria.runtime import RunLimits
from weavria.sessions import SQLiteSessionStore

FILES = ("release.txt", "test-register.csv")


def frozen_prefix() -> tuple[ModelTurn, ...]:
    # 分开两次正文读取, 使退出现场恰有一项需求已经取得原件, 另一项只取得路径。
    def call(tool: str, index: int, field: str) -> ToolCallAction:
        return ToolCallAction(
            call_id=f"{tool}-{index}", tool_name=tool, arguments={field: FILES[index]}
        )

    return (
        ModelTurn(
            decision=ToolBatch(calls=tuple(call("search_snapshot", i, "query") for i in range(2)))
        ),
        *(
            ModelTurn(decision=ToolBatch(calls=(call("read_document", i, "path"),)))
            for i in range(2)
        ),
    )


class ExecutionModel:
    capabilities = ModelCapabilities(tool_calls=True, multi_tool_calls=True)

    def __init__(self, continuation: SessionModelProvider, *, accepted_turns: int = 0) -> None:
        self.prefix = iter(frozen_prefix()[accepted_turns:])
        self.continuation = continuation
        self.calls = 0
        self.finish_request: SessionRequest | None = None

    async def generate_session(self, request: SessionRequest) -> ModelTurn:
        self.calls += 1
        fixed = next(self.prefix, None)
        turn = fixed if fixed is not None else await self.continuation.generate_session(request)
        if isinstance(turn.decision, FinishAction):
            self.finish_request = request
        return turn


def offline_finish() -> FakeSessionProvider:
    archive = Path(__file__).parents[2] / "tests/fixtures/initial_source_rejection.json"
    candidate = FinishAction.model_validate(json.loads(archive.read_bytes())["candidate"])
    return FakeSessionProvider((ModelTurn(decision=candidate),))


def assemble(path: Path, corpus: SnapshotCorpus, model: ExecutionModel) -> AgentHarness:
    case = next(
        c
        for c in TypeAdapter(tuple[Case, ...]).validate_json(DATA.read_bytes())
        if c.name == "editions"
    )
    declaration = ModelResponse(
        action=ToolCallAction(
            call_id="declare",
            tool_name="declare_task_specification",
            arguments=case.specification.model_dump(mode="json", exclude_unset=True),
        )
    )
    setting = load_dataset().model
    counter = OpenAICompatibleTokenCounter(setting.provider_config(), encoding="cl100k_base")
    return AgentHarness.from_config(
        path,
        model=model,
        reasoning_model=FakeModelProvider((declaration,)),
        tools=corpus.registry(documents=True),
        token_counter=counter,
        reasoning_counter=counter,
        config=HarnessConfig(
            configuration_id="admitted-read-recovery/1",
            context=ContextCompilerConfig(
                window_tokens=setting.window_tokens,
                output_tokens=setting.output_tokens,
                safety_tokens=setting.safety_tokens,
            ),
            limits=RunLimits(
                max_duration=120,
                max_model_calls=7,
                max_tool_calls=9,
                max_request_bytes=setting.max_request_bytes,
            ),
            working_records=True,
        ),
        evidence=HarnessEvidence(
            located_reads=SNAPSHOT_ROUTES,
            extractors=(SnapshotCatalogueEvidence(edition_scenario().task.documents(False)),),
        ),
    )


class ExitAtAdmission(SQLiteSessionStore):
    def __init__(self, path: Path, batch: int) -> None:
        super().__init__(path)
        self.remaining = batch

    async def append(self, event: ControlEvent) -> None:
        await super().append(event)
        if isinstance(event.data, BatchAdmitted):
            self.remaining -= 1
            if self.remaining == 0:
                # SQLite 事务已经提交, append 尚未返回, 调度器还没有启动任何兄弟调用。
                os._exit(73)


async def crash_child(path: Path, batch: int) -> None:
    await asyncio.to_thread(path.touch, exist_ok=False)
    harness = assemble(
        path,
        SnapshotCorpus(edition_scenario().task.documents(False)),
        ExecutionModel(offline_finish()),
    )
    await harness.sessions.store.close()
    harness.sessions.store = ExitAtAdmission(path, batch)
    async with harness:
        await harness.create("review")
        await harness.send("review", edition_scenario().task.initial, input_id="original")
    raise RuntimeError("expected the owner to exit at admission")


async def interrupt(path: Path, batch: int = 3) -> None:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "examples.admitted_read_recovery",
        "--crash-child",
        str(path),
        "--batch",
        str(batch),
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, error = await asyncio.wait_for(proc.communicate(), 30)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode != 73:
        raise RuntimeError(f"unexpected process exit {proc.returncode}: {error.decode()}")


def needs(events: tuple[SessionEvent, ...]) -> tuple[bool, ...]:
    snapshot = next(
        e.data.snapshot for e in reversed(events) if isinstance(e.data, SessionSemanticCommitted)
    )
    return tuple(n.acquisition_complete for n in load_need_ledger(snapshot.need_ledger).states)


def visible_originals(request: SessionRequest | None) -> tuple[str, ...]:
    """验收最后一次 Finish 请求中实际可读的正文, 同时支持完整交付和无损的原文摘录。"""
    if request is None:
        return ()
    visible: list[str] = []
    docs = edition_scenario().task.documents(False)
    for index, path in enumerate(FILES):
        body = docs[path]
        raw = TypeAdapter(str).dump_json(body)
        part = RecoveryRange(
            call_id=f"read_document-{index}",
            source_sha256=read_digest(path, body),
            pointer="/text",
            kind="text",
            start=0,
            end=len(body),
            value_bytes=len(raw),
            value_sha256=hashlib.sha256(raw).hexdigest(),
        )
        try:
            validate_recovery_view(request.current, (part,))
        except ContextBuildError:
            continue
        visible.append(path)
    return tuple(visible)


class Outcome(BaseModel):
    run_id: str
    same_run: bool | None
    acquired_before_resume: tuple[bool, ...] | None
    acquired_final: tuple[bool, ...]
    prior_receipts: int
    prior_receipts_preserved: bool
    originals_at_finish: tuple[str, ...]
    model_calls_total: int
    starts: tuple[str, ...]
    backend_reads: tuple[str, ...]
    model_calls_this_process: int
    output: str | None
    delivery_errors: list[str]
    source_errors: list[str]


async def run_arm(
    path: Path, continuation: SessionModelProvider, *, resume_after: int | None = None
) -> Outcome:
    corpus = SnapshotCorpus(edition_scenario().task.documents(False))
    model = ExecutionModel(continuation, accepted_turns=resume_after or 0)
    async with assemble(path, corpus, model) as harness:
        store = harness.sessions.store
        prior = ()
        acquired = None
        old_id = None
        if resume_after is not None:
            (old,) = await store.history("review")
            events = await store.events("review")
            last = next(
                e.data.event for e in reversed(events) if isinstance(e.data, SessionRunEvent)
            )
            if old.status != "interrupted" or not isinstance(last.data, BatchAdmitted):
                raise ValueError("expected an interrupted owner with an admitted batch")
            old_id = old.run_id
            acquired = needs(events)
            prior = await store.run_records("review", old.run_id)
            result = await harness.resume("review", old.run_id)
        else:
            await harness.create("review")
            result = await harness.send(
                "review", edition_scenario().task.initial, input_id="original"
            )
        run = result.session
        records = await store.run_records("review", run.run_id)
        events = await store.events("review")
    verdict = replay(path, edition_scenario().task)["original"]
    if verdict.delivery_errors is None or verdict.source_errors is None:
        raise ValueError("missing terminal delivery grade")
    return Outcome(
        run_id=run.run_id,
        same_run=None if old_id is None else run.run_id == old_id,
        acquired_before_resume=acquired,
        acquired_final=needs(events),
        prior_receipts=len(prior),
        prior_receipts_preserved=records[: len(prior)] == prior,
        originals_at_finish=visible_originals(model.finish_request),
        model_calls_total=sum(
            isinstance(e.data, SessionRunEvent) and isinstance(e.data.event.data, ModelStarted)
            for e in events
        ),
        starts=tuple(
            e.data.event.data.call_id
            for e in events
            if isinstance(e.data, SessionRunEvent) and isinstance(e.data.event.data, ToolStarted)
        ),
        backend_reads=tuple(p for _, p in corpus.reads),
        model_calls_this_process=model.calls,
        output=run.report.output,
        delivery_errors=verdict.delivery_errors,
        source_errors=verdict.source_errors,
    )
