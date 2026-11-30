"""在同一组自主任务上测量首轮实际执行的动作与最终答案。"""

import argparse
import asyncio
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

from examples.dependency_migration import unique_object
from examples.live_memory_formation import Transport
from examples.m1_corpus import SnapshotCorpus
from examples.m1_harness import DATA, load_dataset, load_environment
from examples.pinned_json_delivery import CASES, MANIFEST, materials
from weavria.context import ContextCompilerConfig
from weavria.core import (
    FinishAction,
    ModelOutputRejected,
    ModelStarted,
    ModelTurn,
    SessionRequest,
    SessionRunEvent,
    TaskInput,
    ToolRecorded,
    ToolSucceededObservation,
    TurnDecided,
)
from weavria.harness import AgentHarness, PinnedJsonFieldPolicy
from weavria.models import OpenAICompatibleSessionProvider
from weavria.runtime import RunLimits
from weavria.tools import ToolRegistry


class FirstTurn(OpenAICompatibleSessionProvider):
    """在 Runtime 校验之前只观察首个响应的动作类型与版本。"""

    attempts = 0
    first_kind: str | None = None
    first_version: int | None = None

    async def generate_session(self, request: SessionRequest) -> ModelTurn:
        self.attempts += 1
        turn = await super().generate_session(request)
        if self.attempts == 1:
            self.first_kind = turn.decision.kind
            self.first_version = turn.schema_version
        return turn


async def trial(case: str, database: Path, transport: Transport) -> dict[str, object]:
    data = load_dataset()
    config = replace(data.model.provider_config(), max_output_tokens=1024)
    model = FirstTurn(config, transport=transport)
    bound = None
    target = "src/weavria/context/compiler.py"
    if case == "restore":
        audit = CASES[0]
        docs = await asyncio.to_thread(materials)
        task = audit.task
        expected = json.loads(audit.candidate(docs, stale=False))
        source = SnapshotCorpus(docs).registry(documents=True)
        tools = ToolRegistry((source.get("read_document"),))
        bound = PinnedJsonFieldPolicy(
            task=task,
            reader="read_document",
            reader_version="1",
            manifest_path=MANIFEST,
            manifest_pointer="/channels/restore",
            field_pointer="/name",
        )
    elif case == "catalog":
        archive = await asyncio.to_thread(
            SnapshotCorpus.load, DATA / "corpus.json", data.corpora["repository"]
        )
        tools = ToolRegistry((archive.registry(documents=True).get("search_snapshot"),))
        task = TaskInput(
            schema_version=2,
            json_object_fields=("path",),
            goal=(
                "Consult the frozen repository index. Return the full path ending in "
                "/context/compiler.py as a JSON object with key path."
            ),
        )
        assert target in archive.documents
        expected = {"path": target}
    else:
        tools = ToolRegistry(())
        task = TaskInput(
            schema_version=2,
            json_object_fields=("count",),
            goal=(
                "A batch contains 6 groups of 7 items. Return the total as a JSON integer "
                "under count."
            ),
        )
        expected = {"count": 42}
    before = transport.calls
    async with AgentHarness(
        database,
        model=model,
        tools=tools,
        completion=bound,
        context=ContextCompilerConfig(window_tokens=24000, output_tokens=1024),
        token_counter=model.token_counter(encoding="cl100k_base"),
        limits=RunLimits(
            max_model_calls=6,
            max_tool_calls=3,
            max_request_bytes=48000,
            max_duration=120,
            max_model_duration=45,
        ),
    ) as agent:
        await agent.create("audit")
        result = (
            await agent.send("audit", task.goal, json_object_fields=task.json_object_fields)
        ).session.report
        events = [
            row.data.event.data
            for row in await agent.sessions.store.events("audit", limit=256)
            if isinstance(row.data, SessionRunEvent)
        ]
        # 只计首次 ModelStarted 之后、第二次派发之前的成功回执。后续尝试
        # 中的成功不能回填首轮,空目录检索也不能为找到目标路径得分。
        first_ok = False
        attempts = 0
        for event in events:
            if isinstance(event, ModelStarted):
                attempts += 1
                if attempts > 1:
                    break
            if case == "direct" and isinstance(event, TurnDecided):
                first_ok = isinstance(event.turn.decision, FinishAction)
            if not isinstance(event, ToolRecorded):
                continue
            exchange = event.record.exchange
            obs = exchange.observation
            if not isinstance(obs, ToolSucceededObservation):
                continue
            if case == "restore" and exchange.action.tool_name == "read_document":
                first_ok |= exchange.action.arguments == {"path": MANIFEST}
            if (
                case == "catalog"
                and exchange.action.tool_name == "search_snapshot"
                and event.record.artifact is not None
            ):
                artifact = await agent.sessions.store.get(
                    result.run_id, event.record.artifact.artifact_id
                )
                original = artifact.value
                paths = original.get("paths") if isinstance(original, dict) else None
                first_ok |= isinstance(paths, list) and target in paths
    try:
        answer = json.loads(result.output or "", object_pairs_hook=unique_object)
    except ValueError:
        answer = None
    return dict(
        case=case,
        counter=model.token_counter(encoding="cl100k_base").version,
        first_kind=model.first_kind,
        first_version=model.first_version,
        first_action_ok=first_ok,
        correct=json.dumps(answer, sort_keys=True) == json.dumps(expected, sort_keys=True),
        status=result.status.value,
        rejected=[e.diagnostic.code for e in events if isinstance(e, ModelOutputRejected)],
        provider=transport.observations[before:],
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    load_environment(args.env_file)
    base = os.environ["WEAVRIA_MODEL_BASE_URL"].rstrip("/")
    if (
        base != "https://api.openai.com/v1"
        or os.environ["WEAVRIA_MODEL_NAME"] != load_dataset().model.name
    ):
        raise ValueError("expected frozen M1 provider")
    transport = Transport(base, os.environ["WEAVRIA_MODEL_API_KEY"], 45)
    try:
        with tempfile.TemporaryDirectory() as directory:
            for case in ("restore", "catalog", "direct"):
                print(
                    json.dumps(await trial(case, Path(directory) / (case + ".db"), transport)),
                    flush=True,
                )
    finally:
        await transport.client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
