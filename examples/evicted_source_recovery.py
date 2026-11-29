"""比较上下文逐出后对归档逐段或逐行回取的效果。默认执行离线契约对照。"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, TypeAdapter

from examples.dependency_migration import MANIFEST, frozen_manifest_and_lock, unique_object
from examples.inventory_atp import read_digest
from examples.live_memory_formation import Transport
from examples.m1_corpus import SnapshotCorpus
from examples.m1_harness import load_dataset, load_environment
from weavria.context import ContextBuildError, ContextCompilerConfig, validate_recovery_view
from weavria.core import (
    FinishAction,
    ModelOutputRejected,
    ModelStarted,
    ModelTurn,
    RecoverContext,
    RecoveryLimits,
    RecoveryRange,
    RecoveryResolved,
    RunEnded,
    SessionRequest,
    SessionRunEvent,
    ToolBatch,
    ToolCallAction,
    ToolExchange,
    ToolSucceededObservation,
)
from weavria.models import (
    ModelCapabilities,
    OpenAICompatibleConfig,
    OpenAICompatibleSessionProvider,
    OpenAICompatibleTokenCounter,
    SessionModelProvider,
)
from weavria.runtime import JsonOutputContract, RunLimits
from weavria.sessions import SessionEngine
from weavria.tools import ToolRegistry

type Unit = Literal["passage", "line"]
ARCHIVE = "uv.lock.sdist.tsv"
# 独立从原提交核对,只供事后评分。可见归档覆盖所有含 sdist 的包。
GOLD = {
    "lexical-memory": (
        "snowballstemmer\t3.0.1\t"
        "sha256:6d5eeeec8e9f84d4d56b847692bacf79bc2c8e90c7f80ca4444ff8b6f2e52895"
    ),
    "tokenization": (
        "tiktoken\t0.14.0\tsha256:231dec90efcdccf1b565a1416107736f1e09b1a08fe736ef9d6363e626d03874"
    ),
}
WINDOW = 10240
OUTPUT = 1024
MODEL_CALLS = 7
ANSWER_FIELDS = ("package", "version", "sha256", "source", "quote")


class FinishTransport(Transport):
    """仅累计完整独立对象的次数,正文不离开本次解析。"""

    direct_objects: int = 0

    async def complete(self, body: dict[str, Any]) -> object:
        response = await super().complete(body)
        if isinstance(response, dict):
            try:
                first = cast(dict[str, Any], response)["choices"][0]
                parsed = json.loads(first["message"]["content"], object_pairs_hook=unique_object)
                if first["finish_reason"] == "stop" and isinstance(parsed, dict):
                    self.direct_objects += int(parsed.keys() == set(ANSWER_FIELDS))
            except (TypeError, KeyError, ValueError, IndexError):
                pass
            return cast(dict[str, Any], response)
        return response


def materials() -> dict[str, str]:
    manifest, lock = frozen_manifest_and_lock()
    archive = "package\tversion\tsdist_hash\n" + "".join(
        f"{p['name']}\t{p['version']}\t{p['sdist']['hash']}\n"
        for p in tomllib.loads(lock)["package"]
        if "sdist" in p
    )
    return {ARCHIVE: archive, MANIFEST: manifest}


def visible(request: SessionRequest, part: RecoveryRange) -> bool:
    try:
        validate_recovery_view(request.current, (part,))
    except ContextBuildError:
        return False
    return True


def citation_range(body: str, row: str) -> RecoveryRange:
    # 以原件字符偏移和 JSON 编码摘要检查交付给模型的那一段,不能用历史工具成功冒充可见。
    start = body.index(row + "\n")
    raw = TypeAdapter(str).dump_json(row)
    return RecoveryRange(
        call_id="archive",
        source_sha256=read_digest(ARCHIVE, body),
        pointer="/text",
        kind="text",
        start=start,
        end=start + len(row),
        value_bytes=len(raw),
        value_sha256=hashlib.sha256(raw).hexdigest(),
    )


class CollectionPrefix:
    capabilities = ModelCapabilities(True, True)

    def __init__(self, continuation: SessionModelProvider) -> None:
        self.continuation = continuation
        self.requests: list[SessionRequest] = []
        self.finish: SessionRequest | None = None
        self.recovery_actions: list[RecoverContext] = []

    async def generate_session(self, request: SessionRequest) -> ModelTurn:
        self.requests.append(request)
        i = len(self.requests)
        if i <= 2:
            call_id, path = (("archive", ARCHIVE), ("manifest", MANIFEST))[i - 1]
            return ModelTurn(
                decision=ToolBatch(
                    calls=(
                        ToolCallAction(
                            call_id=call_id,
                            tool_name="read_document",
                            arguments={"path": path},
                        ),
                    )
                )
            )
        turn = await self.continuation.generate_session(request)
        if isinstance(turn.decision, RecoverContext):
            self.recovery_actions.append(turn.decision)
        if isinstance(turn.decision, FinishAction):
            self.finish = request
        return turn


@dataclass(frozen=True)
class RecordedReply:
    content: str

    async def complete(self, body: dict[str, Any]) -> object:
        return {"choices": [{"message": {"content": self.content}, "finish_reason": "stop"}]}


class OfflineLookup:
    """固定查询策略只用于验证两臂可复现;只从当前请求提取答案。"""

    capabilities = ModelCapabilities(True, True)

    def __init__(self, group: str, *, raw_finish: bool = False) -> None:
        self.group = group
        self.raw_finish = raw_finish
        self.package: str | None = None

    async def generate_session(self, request: SessionRequest) -> ModelTurn:
        chunks: dict[str, list[str]] = {}
        for e in request.current.history:
            if not isinstance(e, ToolExchange) or not isinstance(
                e.observation, ToolSucceededObservation
            ):
                continue
            out = e.observation.output
            if not isinstance(out, dict):
                continue
            data, parts = out.get("data"), out.get("passages")
            if isinstance(data, dict) and isinstance(data.get("text"), str):
                chunks[e.action.call_id] = [str(data["text"])]
            elif isinstance(parts, list):
                chunks[e.action.call_id] = [
                    str(p["value"])
                    for p in parts
                    if isinstance(p, dict)
                    and p.get("pointer") == "/text"
                    and isinstance(p.get("value"), str)
                ]
        if self.package is None and chunks.get("manifest"):
            extras = tomllib.loads(chunks["manifest"][0])["project"]["optional-dependencies"]
            self.package = re.split(r"[<>=]", extras[self.group][0])[0]
            return ModelTurn(schema_version=2, decision=RecoverContext(query=self.package))
        for chunk in chunks.get("archive", []):
            for row in chunk.splitlines():
                fields = row.split("\t")
                if len(fields) == 3 and fields[0] == self.package:
                    answer = json.dumps(
                        dict(
                            package=fields[0],
                            version=fields[1],
                            sha256=fields[2],
                            source=ARCHIVE,
                            quote=row,
                        )
                    )
                    if self.raw_finish:
                        # 每臂回放同一供应商正文,只让真实适配器决定它能否成为候选。
                        return await OpenAICompatibleSessionProvider(
                            OpenAICompatibleConfig(model="offline", max_output_tokens=OUTPUT),
                            transport=RecordedReply(answer),
                        ).generate_session(request)
                    return ModelTurn(decision=FinishAction(output=answer))
        return ModelTurn(decision=FinishAction(output="{}"))


class Outcome(BaseModel):
    status: str
    early_visible: bool
    evicted: bool
    correct: bool
    citation_correct: bool
    citation_visible_at_finish: bool
    backend_reads: tuple[str, ...]
    visible_after_eviction: bool
    queries_with_package: int
    recovery_methods: tuple[str, ...]
    recovery_statuses: tuple[str, ...]
    recovered_bytes: int
    model_requests: int
    recovered_notices: int
    recoveries_in_next_request: int
    recoveries_on_last_call: tuple[str, ...]
    end_reason: str
    model_output_errors: tuple[str, ...]


async def trial(
    db: Path,
    docs: dict[str, str],
    group: str,
    unit: Unit,
    continuation: SessionModelProvider,
    *,
    window: int = WINDOW,
    max_model_calls: int = MODEL_CALLS,
    delivery_budget_guidance: bool = False,
    direct_finish: bool = False,
    check_field_types: bool = False,
) -> Outcome:
    prefix = CollectionPrefix(continuation)
    corpus = SnapshotCorpus(docs)
    tools = ToolRegistry((corpus.registry(documents=True).get("read_document"),))
    settings = load_dataset().model.model_copy(update={"output_tokens": OUTPUT})
    counter = OpenAICompatibleTokenCounter(settings.provider_config(), encoding="cl100k_base")
    goal = (
        f"Verify the one direct optional dependency of the {group} extra using {MANIFEST} "
        f"and {ARCHIVE}. Return one JSON object with package, version, sha256 "
        "(including the sha256: prefix), source (the lock inventory filename), and quote "
        "(its exact TSV record, tabs included, without the newline). The archive and manifest "
        "are read once each. Use the accepted sources for verification. Never guess missing data."
    )
    async with SessionEngine(
        db,
        model=prefix,
        tools=tools,
        token_counter=counter,
        completion=JsonOutputContract(dict.fromkeys(ANSWER_FIELDS, "string"))
        if check_field_types
        else None,
        context_compiler=ContextCompilerConfig(
            window_tokens=window, output_tokens=OUTPUT, safety_tokens=128, policy="recent"
        ),
        context_recovery=RecoveryLimits(
            schema_version=4 if delivery_budget_guidance else 3,
            delivery_budget_guidance=delivery_budget_guidance,
            retention="chain",
            query_unit=unit,
            max_bytes_per_round=128,
            max_total_bytes=384,
            max_rounds=3,
            max_ranges=1,
        ),
        limits=RunLimits(
            max_tool_calls=2,
            max_model_calls=max_model_calls,
            max_duration=120,
            max_model_duration=45,
            max_request_bytes=32000,
        ),
    ) as engine:
        await engine.create("audit")
        run = await engine.send(
            "audit", goal, json_object_fields=ANSWER_FIELDS if direct_finish else ()
        )
        events = await engine.store.events("audit", limit=256)
    # 预编译和回取事件都不能证明模型收到原文。事件中的 ModelStarted 序号
    # 对应探针观察的真实请求, 用每条成功回取的全部区间核对紧随其后的输入。
    calls = delivered = 0
    resolved: list[tuple[int, RecoveryResolved]] = []
    end_reason = ""
    model_output_errors: list[str] = []
    for entry in events:
        if not isinstance(entry.data, SessionRunEvent):
            continue
        data = entry.data.event.data
        if isinstance(data, ModelStarted):
            calls += 1
        elif isinstance(data, RecoveryResolved):
            resolved.append((calls, data))
        elif isinstance(data, ModelOutputRejected):
            model_output_errors.append(data.diagnostic.code)
        elif isinstance(data, RunEnded):
            end_reason = data.reason
    if len(prefix.requests) != calls or not end_reason:
        raise ValueError("model input probe does not match the run journal")
    for ordinal, event in resolved:
        if (
            event.ranges
            and ordinal < calls
            and all(visible(prefix.requests[ordinal], part) for part in event.ranges)
        ):
            delivered += 1
    notices = [event.notice for _, event in resolved]
    row = GOLD[group]
    part = citation_range(docs[ARCHIVE], row)
    package, version, digest = row.split("\t")
    try:
        answer = TypeAdapter(dict[str, str]).validate_python(
            json.loads(run.report.output or "", object_pairs_hook=unique_object), strict=True
        )
    except ValueError:
        answer = {}
    return Outcome(
        status=run.report.status.value,
        early_visible=len(prefix.requests) >= 2 and visible(prefix.requests[1], part),
        evicted=len(prefix.requests) >= 3
        and not visible(prefix.requests[2], part)
        and digest not in prefix.requests[2].model_dump_json(),
        correct=all(
            answer.get(k) == v
            for k, v in dict(package=package, version=version, sha256=digest).items()
        ),
        citation_correct=answer.get("source") == ARCHIVE and answer.get("quote") == row,
        citation_visible_at_finish=prefix.finish is not None and visible(prefix.finish, part),
        backend_reads=tuple(p for _, p in corpus.reads),
        visible_after_eviction=any(visible(r, part) for r in prefix.requests[3:]),
        queries_with_package=sum(
            package.casefold() in (a.query or "").casefold() for a in prefix.recovery_actions
        ),
        recovery_methods=tuple("query" if a.query else "address" for a in prefix.recovery_actions),
        recovery_statuses=tuple(n.status for n in notices),
        recovered_bytes=sum(n.recovered_bytes for n in notices),
        model_requests=len(prefix.requests),
        recovered_notices=sum(n.status == "recovered" for n in notices),
        recoveries_in_next_request=delivered,
        recoveries_on_last_call=tuple(
            e.notice.status for ordinal, e in resolved if ordinal == max_model_calls
        ),
        end_reason=end_reason,
        model_output_errors=tuple(model_output_errors),
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--pairs", type=int, choices=range(1, 6), default=1)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--compare-finish-format",
        action="store_true",
        help="固定按行回取与预算提示, 比较宿主声明的直接 JSON 交付",
    )
    comparison.add_argument(
        "--compare-delivery-budget", action="store_true", help="固定按行回取, 比较交付预算提示开关"
    )
    parser.add_argument(
        "--model-calls",
        type=int,
        choices=(4, MODEL_CALLS),
        default=MODEL_CALLS,
        help="四次决策只容纳两次固定读取、一次自主取证和一次提交",
    )
    args = parser.parse_args()
    docs = await asyncio.to_thread(materials)
    model = load_dataset().model.model_copy(update={"output_tokens": OUTPUT})
    transport = None
    if args.live:
        load_environment(args.env_file)
        base = os.environ["WEAVRIA_MODEL_BASE_URL"].rstrip("/")
        if base != "https://api.openai.com/v1" or os.environ["WEAVRIA_MODEL_NAME"] != model.name:
            raise ValueError("expected frozen M1 provider")
        transport = FinishTransport(base, os.environ["WEAVRIA_MODEL_API_KEY"], 45)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for pair in range(1, args.pairs + 1):
                for i, group in enumerate(GOLD):
                    arms: tuple[tuple[Unit, bool, bool], ...] = (
                        (("line", True, False), ("line", True, True))
                        if args.compare_finish_format
                        else (("line", False, False), ("line", True, False))
                        if args.compare_delivery_budget
                        else (("passage", False, False), ("line", False, False))
                    )
                    for unit, guided, direct in arms if (pair + i) % 2 else reversed(arms):
                        offset = transport.calls if transport else 0
                        direct_before = transport.direct_objects if transport else 0
                        model_port = (
                            OpenAICompatibleSessionProvider(
                                model.provider_config(), transport=transport
                            )
                            if transport
                            else OfflineLookup(group, raw_finish=args.compare_finish_format)
                        )
                        outcome = await trial(
                            Path(tmp) / f"{pair}-{group}-{unit}-{guided}-{direct}.db",
                            docs,
                            group,
                            unit,
                            model_port,
                            max_model_calls=args.model_calls,
                            delivery_budget_guidance=guided,
                            direct_finish=direct,
                            check_field_types=args.compare_finish_format,
                        )
                        print(
                            json.dumps(
                                dict(
                                    pair=pair,
                                    group=group,
                                    unit=unit,
                                    max_model_calls=args.model_calls,
                                    delivery_budget_guidance=guided,
                                    direct_finish=direct,
                                    raw_answer_objects=(transport.direct_objects - direct_before)
                                    if transport
                                    else None,
                                    **outcome.model_dump(),
                                    provider=transport.observations[offset:] if transport else [],
                                )
                            ),
                            flush=True,
                        )
                        if not (outcome.early_visible and outcome.evicted):
                            raise ValueError("trial did not reproduce eviction")
    finally:
        if transport is not None:
            await transport.client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
