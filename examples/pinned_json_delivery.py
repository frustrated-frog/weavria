"""在同一任务的两个真实历史配置上比较版本选择与逐字引用。"""

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from examples.dependency_migration import unique_object
from examples.live_memory_formation import Transport
from examples.m1_corpus import SnapshotCorpus
from examples.m1_harness import load_dataset, load_environment
from weavria.context import ContextCompilerConfig
from weavria.core import (
    CompletionChecked,
    CompletionDecision,
    CompletionRepair,
    FinishAction,
    ModelOutputRejected,
    ModelTurn,
    RunEnded,
    SessionRequest,
    SessionRunEvent,
    TaskInput,
    ToolBatch,
    ToolCallAction,
)
from weavria.harness import AgentHarness, PinnedJsonFieldPolicy
from weavria.models import (
    ModelCapabilities,
    OpenAICompatibleSessionProvider,
    OpenAICompatibleTokenCounter,
    SessionModelProvider,
)
from weavria.runtime import CompletionContext, RunLimits
from weavria.tools import ToolRegistry

MANIFEST = "deployment.json"
FIELDS = ("source", "sha256", "value", "quote")
FILES = ("amber.json", "birch.json")
PINS = (
    (
        "cc216382443ec1a37a4d98aa6c8bb31ad9e20a93",
        "104e5b9220d8e72d7aa1dbfd173b63eb75c03e04cc00cc1dd9db65d3774cd81a",
    ),
    (
        "c2401caddb9f8ef3539e1daf0c4f9c314a7d85df",
        "5480fc4039e38943098c424f90ad62a04ca3f2b4382f75216acb8144f76fb22a",
    ),
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def materials() -> dict[str, str]:
    docs: dict[str, str] = {}
    for path, (revision, digest) in zip(FILES, PINS, strict=True):
        raw = subprocess.check_output(
            ["git", "show", f"{revision}:examples/data/m1_harness/cases.json"],
            cwd=Path(__file__).resolve().parents[1],
        )
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("changed frozen configuration")
        full = raw.decode()
        start = full.index('"model": {') + len('"model": ')
        model, end = json.JSONDecoder().raw_decode(full, start)
        if model != json.loads(full)["model"]:
            raise ValueError("excerpt not the model configuration")
        docs[path] = full[start:end]
    entries = {p: {"path": p, "sha256": sha(body)} for p, body in docs.items()}
    docs[MANIFEST] = json.dumps(
        {
            "channels": {"restore": entries[FILES[0]], "rollout": entries[FILES[1]]},
            "editions": entries,
        }
    )
    return docs


@dataclass(frozen=True)
class Case:
    channel: str
    key: str
    source: str
    gold: str
    other: str

    @property
    def task(self) -> TaskInput:
        goal = (
            f"Audit the {self.channel} channel in deployment.json. The two archived model "
            f"configurations disagree. Report /{self.key} from the applicable edition. "
            "Use its path as source, the SHA-256 of its original UTF-8 text as sha256, "
            "the scalar as value, and the exact JSON member (key through value, without "
            "outer indentation or trailing comma) as quote. Return one JSON object."
        )
        return TaskInput(schema_version=2, goal=goal, json_object_fields=FIELDS)

    def candidate(self, docs: dict[str, str], *, stale: bool) -> str:
        source = next(p for p in FILES if p != self.source) if stale else self.source
        value = self.other if stale else self.gold
        # 金标与各版的人工核对值只用于评分及注入错误候选,不会进入模型指令或完成策略。
        return json.dumps(
            dict(
                source=source,
                sha256=sha(docs[source]),
                value=value,
                quote=f'"{self.key}": "{value}"',
            )
        )


CASES = (
    Case("restore", "name", FILES[0], "deepseek-flash", "gpt-6-luna"),
    Case("rollout", "reasoning_effort", FILES[1], "medium", "none"),
)


class CitedEdition:
    """对照组也严格核验原文、摘要和字段,允许候选自行选取归档版。"""

    def __init__(self, policy: PinnedJsonFieldPolicy) -> None:
        self.policy = policy
        self.version = "self-selected/1-" + policy.version

    async def verify(self, context: CompletionContext) -> CompletionDecision:
        try:
            obj = json.loads(context.candidate.output, object_pairs_hook=unique_object)
            path = obj["source"]
            if path not in FILES:
                raise ValueError("unknown edition")
        except (TypeError, KeyError, ValueError):
            return CompletionRepair(
                issue_codes=("citation_shape",), guidance="Cite an archived source."
            )
        return await self.policy.model_copy(
            update={"manifest_pointer": "/editions/" + path}
        ).verify(context)


class Probe:
    capabilities = ModelCapabilities(True, True)

    def __init__(
        self,
        case: Case,
        docs: dict[str, str],
        free: SessionModelProvider | None,
        inject: bool,
        reverse: bool,
        preload: bool,
    ) -> None:
        self.case, self.docs, self.free, self.inject = case, docs, free, inject
        self.paths = (MANIFEST, *(reversed(FILES) if reverse else FILES))
        self.requests = 0
        self.preload = preload or inject or free is None

    async def generate_session(self, request: SessionRequest) -> ModelTurn:
        self.requests += 1
        # 自由运行从空历史开始。固定读取前缀的试验可单独观察模型选版与纠错。
        if self.preload and self.requests <= len(self.paths):
            return ModelTurn(
                decision=ToolBatch(
                    calls=(
                        ToolCallAction(
                            tool_name="read_document",
                            call_id=f"read-{self.requests}",
                            arguments={"path": self.paths[self.requests - 1]},
                        ),
                    )
                )
            )
        if self.inject and self.requests == 4:
            return ModelTurn(
                decision=FinishAction(output=self.case.candidate(self.docs, stale=True))
            )
        if self.free is None:
            return ModelTurn(
                decision=FinishAction(output=self.case.candidate(self.docs, stale=False))
            )
        return await self.free.generate_session(request)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--inject-wrong-edition", action="store_true")
    parser.add_argument("--preload-editions", action="store_true", help="先读清单和两版原件")
    parser.add_argument("--pairs", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    docs = await asyncio.to_thread(materials)
    config = replace(load_dataset().model.provider_config(), max_output_tokens=1024)
    transport = None
    if args.live:
        load_environment(args.env_file)
        base = os.environ["WEAVRIA_MODEL_BASE_URL"].rstrip("/")
        if base != "https://api.openai.com/v1" or os.environ["WEAVRIA_MODEL_NAME"] != config.model:
            raise ValueError("expected frozen M1 provider")
        transport = Transport(base, os.environ["WEAVRIA_MODEL_API_KEY"], 45)
    model = OpenAICompatibleSessionProvider(config, transport=transport) if transport else None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for pair in range(args.pairs):
                for i, case in enumerate(CASES):
                    bound = PinnedJsonFieldPolicy(
                        task=case.task,
                        reader="read_document",
                        reader_version="1",
                        manifest_path=MANIFEST,
                        manifest_pointer="/channels/" + case.channel,
                        field_pointer="/" + case.key,
                    )
                    for pinned in (False, True) if (pair + i) % 2 == 0 else (True, False):
                        before = transport.calls if transport else 0
                        probe = Probe(
                            case,
                            docs,
                            model,
                            args.inject_wrong_edition,
                            bool((pair + i) % 2),
                            args.preload_editions,
                        )
                        corpus = SnapshotCorpus(docs)
                        tools = ToolRegistry(
                            (corpus.registry(documents=True).get("read_document"),)
                        )
                        async with AgentHarness(
                            Path(tmp) / f"{pair}-{i}-{pinned}.db",
                            model=probe,
                            tools=tools,
                            context=ContextCompilerConfig(window_tokens=24000, output_tokens=1024),
                            token_counter=OpenAICompatibleTokenCounter(
                                config, encoding="cl100k_base"
                            ),
                            limits=RunLimits(
                                max_model_calls=6,
                                max_tool_calls=3,
                                max_request_bytes=48000,
                                max_duration=120,
                                max_model_duration=45,
                            ),
                            completion=bound if pinned else CitedEdition(bound),
                        ) as harness:
                            await harness.create("audit")
                            result = (
                                await harness.send(
                                    "audit", case.task.goal, json_object_fields=FIELDS
                                )
                            ).session
                            events = await harness.sessions.store.events("audit", limit=256)
                        run_events = [
                            entry.data.event.data
                            for entry in events
                            if isinstance(entry.data, SessionRunEvent)
                        ]
                        checks = [
                            e.assessment for e in run_events if isinstance(e, CompletionChecked)
                        ]
                        try:
                            delivered = json.loads(
                                result.report.output or "", object_pairs_hook=unique_object
                            )
                        except ValueError:
                            delivered = None
                        print(
                            json.dumps(
                                dict(
                                    pair=pair + 1,
                                    channel=case.channel,
                                    pinned=pinned,
                                    injected=args.inject_wrong_edition,
                                    preloaded=probe.preload,
                                    status=result.report.status.value,
                                    reason=next(
                                        (e.reason for e in run_events if isinstance(e, RunEnded)),
                                        None,
                                    ),
                                    error=result.report.error.category.value
                                    if result.report.error
                                    else None,
                                    rejected=[
                                        e.diagnostic.code
                                        for e in run_events
                                        if isinstance(e, ModelOutputRejected)
                                    ],
                                    correct=delivered
                                    == json.loads(case.candidate(docs, stale=False)),
                                    published_wrong_edition=delivered
                                    == json.loads(case.candidate(docs, stale=True)),
                                    checks=[
                                        list(c.decision.issue_codes)
                                        if isinstance(c.decision, CompletionRepair)
                                        else c.decision.kind
                                        for c in checks
                                    ],
                                    evidence=[c.evidence_call_ids for c in checks],
                                    requests=probe.requests,
                                    reads=corpus.reads,
                                    provider=transport.observations[before:] if transport else [],
                                )
                            ),
                            flush=True,
                        )
    finally:
        if transport:
            await transport.client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
