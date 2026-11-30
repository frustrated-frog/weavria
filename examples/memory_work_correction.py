"""在两条配置核验分支完成后提交记忆更正,比较保留成果与从头运行。"""

import argparse
import asyncio
import hashlib
import json
import os
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, JsonValue

from examples.live_memory_formation import Transport
from examples.m1_harness import load_dataset, load_environment
from examples.pinned_json_delivery import FILES, materials
from weavria.context import ContextCompilerConfig
from weavria.core import (
    CompletionChecked,
    CompletionRepair,
    FinishAction,
    ModelTurn,
    SessionRequest,
    SessionRunEvent,
    TaskInput,
    ToolBatch,
    ToolCallAction,
    ToolExchange,
    ToolRecorded,
    ToolSucceededObservation,
)
from weavria.harness import MemoryWorkPolicy
from weavria.memory import (
    MemoryAccess,
    MemoryAssertion,
    MemoryBatch,
    MemoryMutation,
    MemoryScope,
    MemorySource,
    SQLiteMemoryStore,
)
from weavria.models import (
    ModelCapabilities,
    OpenAICompatibleSessionProvider,
    OpenAICompatibleTokenCounter,
    SessionModelProvider,
)
from weavria.runtime import RunLimits
from weavria.sessions import SessionEngine
from weavria.tools import PolicyDecision, ToolContext, ToolDescriptor, ToolRegistry, TypedTool

SCOPE = MemoryScope(kind="project", key="archive-audit", tenant_id="fixture")
ACCESS = MemoryAccess(principal_id="auditor", readable_scopes=(SCOPE,), writable_scopes=(SCOPE,))
AT = datetime(2026, 1, 1, tzinfo=UTC)
FIELDS = ("preview", "stable")
TASK = TaskInput(
    schema_version=2,
    json_object_fields=FIELDS,
    goal=(
        "Audit the preview and stable channels. For each, read its current task fact and pass the "
        "returned artifact_id to inspect_edition as source. Report each edition's model name as a "
        "JSON string keyed by channel. Reuse verified results when possible."
    ),
)


async def remember(
    store: SQLiteMemoryStore, key: str, edition: str, serial: int, prior: str | None = None
) -> None:
    text = f"{key} uses {edition}"
    identity = f"{key}-{serial}"
    src = MemorySource(
        source_id=identity,
        scope=SCOPE,
        reference="fixture/" + identity,
        content_sha256=hashlib.sha256(text.encode()).hexdigest(),
        origin="user",
        observed_at=AT,
    )
    claim = MemoryAssertion(
        memory_id=identity,
        scope=SCOPE,
        subject="deployment",
        predicate=key,
        value=edition,
        text=text,
        source_ids=(identity,),
        authority="release-owner",
        confidence=1.0,
        epistemic_status="stated",
        valid_from=AT,
    )
    mutation = MemoryMutation(
        operation="supersede" if prior else "add",
        assertion=claim,
        target_id=prior,
        expected_revision=1 if prior else None,
        reason="accepted fixture change",
    )
    await store.commit(
        ACCESS,
        MemoryBatch(
            batch_id=identity,
            scope=SCOPE,
            policy_version="fixture/1",
            sources=(src,),
            mutations=(mutation,),
        ),
    )


class Source(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    source: str


class Result(BaseModel):
    value: str


def inspector(docs: dict[str, str]) -> TypedTool[Source, Result]:
    async def inspect(args: Source, ctx: ToolContext) -> Result:
        body = (await ctx.read_artifact(args.source)).value
        if (
            not isinstance(body, dict)
            or not isinstance(path := body.get("value"), str)
            or path not in FILES
        ):
            raise ValueError("source must name a frozen edition")
        return Result(value=json.loads(docs[path])["name"])

    return TypedTool(
        name="inspect_edition",
        version="1",
        description="Read the edition named by a fact artifact and return its model name.",
        input_type=Source,
        output_type=Result,
        execute=inspect,
        artifact_read_inputs=("source",),
        sensitivity="private",
    )


class FixtureAccess:
    def __init__(self, tools: ToolRegistry) -> None:
        self.descriptors = tools.descriptors

    async def authorize(
        self, run_id: str, descriptor: ToolDescriptor, arguments: JsonValue
    ) -> PolicyDecision:
        return PolicyDecision(
            descriptor in self.descriptors, "fixture-grant/1", "fixture archive and task facts"
        )


class Driver:
    capabilities = ModelCapabilities(True, True)

    def __init__(
        self,
        changed: str,
        correct: Callable[[], Awaitable[None]] | None,
        free: SessionModelProvider | None,
    ) -> None:
        self.changed, self.correct, self.free = changed, correct, free
        self.steps = 0

    async def generate_session(self, request: SessionRequest) -> ModelTurn:
        self.steps += 1
        step = self.steps
        if self.correct and step == 3:
            await self.correct()
            return ModelTurn(
                decision=FinishAction(output=json.dumps(dict.fromkeys(FIELDS, "deepseek-flash")))
            )
        if self.free and (not self.correct or step > 3):
            return await self.free.generate_session(request)
        if self.correct and step > 3:
            keys = (self.changed,)
            step -= 3
        else:
            keys = FIELDS
        if step in (1, 2):
            calls: list[ToolCallAction] = []
            for key in keys:
                if step == 1:
                    call = ToolCallAction(
                        tool_name="read_task_fact",
                        call_id=f"fact-{key}-{self.steps}",
                        arguments={"predicate": key},
                    )
                else:
                    source = next(
                        e.observation.output["artifact_id"]
                        for e in reversed(request.current.history)
                        if isinstance(e, ToolExchange)
                        and isinstance(e.observation, ToolSucceededObservation)
                        and e.action.arguments == {"predicate": key}
                        and isinstance(e.observation.output, dict)
                    )
                    call = ToolCallAction(
                        tool_name="inspect_edition",
                        call_id=f"inspect-{key}-{self.steps}",
                        arguments={"source": source},
                    )
                calls.append(call)
            return ModelTurn(decision=ToolBatch(calls=tuple(calls)))
        return ModelTurn(
            decision=FinishAction(
                output=json.dumps(
                    {k: "gpt-6-luna" if k == self.changed else "deepseek-flash" for k in FIELDS}
                )
            )
        )


async def trial(
    path: Path, changed: str, restart: bool, free: SessionModelProvider | None
) -> dict[str, object]:
    docs = await asyncio.to_thread(materials)
    config = replace(load_dataset().model.provider_config(), max_output_tokens=1024)
    checked: list[str] = []
    reads: list[str] = []
    computations: list[str] = []
    async with SQLiteMemoryStore(path / "memory") as store:
        for key in FIELDS:
            await remember(store, key, FILES[0], 1)

        async def correct() -> None:
            await remember(store, changed, FILES[1], 2, prior=f"{changed}-1")

        compute = inspector(docs)
        policy = MemoryWorkPolicy(
            store,
            scope=SCOPE,
            access=ACCESS,
            subject="deployment",
            valid_at=AT,
            task=TASK,
            producer=compute.descriptor,
        )
        tools = ToolRegistry((policy.read_tool(), compute))
        result = None
        for run in range(2 if restart else 1):
            # 两臂都先接收同一组已完成工作和过期候选。基线在被拒后从空会话重做,
            # 将总预算扣掉已用的三次决策和四次工具派发;选择性复核沿用原 Run。
            model = Driver(changed, correct if run == 0 else None, free)
            async with SessionEngine(
                path / f"session-{run}",
                model=model,
                tools=tools,
                policy=FixtureAccess(tools),
                completion=policy,
                limits=RunLimits(
                    max_model_calls=(3 if run == 0 else 5) if restart else 8,
                    max_tool_calls=8 if run == 1 else 12,
                    max_request_bytes=48000,
                    max_duration=120,
                    max_model_duration=45,
                ),
                context_compiler=ContextCompilerConfig(window_tokens=24000, output_tokens=1024),
                token_counter=OpenAICompatibleTokenCounter(config, encoding="cl100k_base"),
            ) as engine:
                await engine.create("audit")
                result = (await engine.send("audit", TASK.goal, json_object_fields=FIELDS)).report
                events = await engine.store.events("audit", limit=256)
                keys_by_artifact: dict[str, str] = {}
                for row in events:
                    if not isinstance(row.data, SessionRunEvent):
                        continue
                    event = row.data.event.data
                    if isinstance(event, CompletionChecked):
                        decision = event.assessment.decision
                        checked.append(
                            decision.guidance
                            if isinstance(decision, CompletionRepair)
                            else decision.kind
                        )
                    if isinstance(event, ToolRecorded):
                        record = event.record
                        args = record.exchange.action.arguments
                        if record.exchange.action.tool_name == "read_task_fact":
                            key = str(args.get("predicate"))
                            reads.append(key)
                            if record.artifact:
                                keys_by_artifact[record.artifact.artifact_id] = key
                        if record.exchange.action.tool_name == "inspect_edition":
                            computations.append(
                                keys_by_artifact.get(str(args.get("source")), "unknown")
                            )
        assert result is not None
        expected = {k: "gpt-6-luna" if k == changed else "deepseek-flash" for k in FIELDS}
        try:
            output = json.loads(result.output or "")
        except ValueError:
            output = None
        return dict(
            changed=changed,
            restart=restart,
            status=result.status.value,
            correct=output == expected,
            checks=checked,
            reads=reads,
            computations=computations,
        )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    transport = None
    model = None
    if args.live:
        load_environment(args.env_file)
        config = replace(load_dataset().model.provider_config(), max_output_tokens=1024)
        base = os.environ["WEAVRIA_MODEL_BASE_URL"].rstrip("/")
        if base != "https://api.openai.com/v1" or os.environ["WEAVRIA_MODEL_NAME"] != config.model:
            raise ValueError("expected frozen M1 provider")
        transport = Transport(base, os.environ["WEAVRIA_MODEL_API_KEY"], 45)
        model = OpenAICompatibleSessionProvider(config, transport=transport)
    try:
        for key in FIELDS:
            for restart in (True, False) if key == "preview" else (False, True):
                with tempfile.TemporaryDirectory() as directory:
                    before = transport.calls if transport else 0
                    row = await trial(Path(directory), key, restart, model)
                    row["provider"] = transport.observations[before:] if transport else []
                    print(json.dumps(row), flush=True)
    finally:
        if transport:
            await transport.client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
