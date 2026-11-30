"""在 SQLite 会话中核对多个配置来源。固定批次和慢源故障以比较截止时的交付。"""

import argparse
import asyncio
import json
import os
import subprocess
import tempfile
import tomllib
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel

from examples.live_memory_formation import Transport
from examples.m1_harness import load_dataset, load_environment
from weavria.core import (
    CallSkipped,
    ControlRequest,
    FinalizationStarted,
    FinishAction,
    ModelResponse,
    ModelStarted,
    ModelTurn,
    RunEnded,
    SessionRequest,
    SessionRunEvent,
    TaskInput,
    ToolBatch,
    ToolCallAction,
    ToolRecorded,
)
from weavria.evaluation import (
    PartialDeliveryCase,
    PartialDeliveryField,
    bind_partial_delivery,
    summarize_partial_deliveries,
)
from weavria.harness import (
    CapabilityNeed,
    CompletionCriterion,
    InformationNeed,
    ModelTaskInterpreter,
    TaskAwareSessionPreparer,
    TaskSpecification,
    TaskUnderstandingEngine,
)
from weavria.models import (
    FakeModelProvider,
    ModelCapabilities,
    OpenAICompatibleSessionProvider,
    SessionModelProvider,
)
from weavria.runtime import RunLimits, SystemClock, ToolScheduling
from weavria.sessions import SessionEngine
from weavria.tools import ToolContext, ToolRegistry, TypedTool

FIELDS = ("local", "mirror", "archive")
COMMIT = "511b741"


class Query(BaseModel):
    source: str


class Result(BaseModel):
    copies: dict[str, str]


class ExperimentClock(SystemClock):
    offset = 0.0

    def monotonic(self) -> float:
        return super().monotonic() + self.offset


class Driver:
    capabilities = ModelCapabilities(tool_calls=True, multi_tool_calls=True)

    def __init__(self, gold: dict[str, str], live: SessionModelProvider | None) -> None:
        self.gold, self.live = gold, live
        self.calls = 0
        self.last_request: ControlRequest | None = None

    async def generate_session(self, request: SessionRequest) -> ModelTurn:
        self.calls += 1
        self.last_request = request.current
        if self.calls == 1:
            # 首轮在所有版本发出完全相同的工具提案。真正的收尾请求才交给被测模型。
            return ModelTurn(
                decision=ToolBatch(
                    calls=tuple(
                        ToolCallAction(
                            call_id=source,
                            tool_name="open_archive" if source == "archive" else "read_copy",
                            arguments={"source": source},
                        )
                        for source in FIELDS
                    )
                )
            )
        if self.live:
            return await self.live.generate_session(request)
        return ModelTurn(decision=FinishAction(output=json.dumps(self.gold)))


def manifest_bytes() -> bytes:
    return subprocess.check_output(
        ["git", "show", f"{COMMIT}:pyproject.toml"], cwd=Path(__file__).resolve().parents[1]
    )


async def trial(
    path: Path, field: str, live: SessionModelProvider | None, *, compare_answers: bool = False
) -> dict[str, object]:
    gold = {
        "local": {"requires-python": ">=3.12", "version": "0.0.0"}[field],
        "mirror": "timeout",
        "archive": "not_checked",
    }
    files = await asyncio.to_thread(manifest_bytes)
    clock = ExperimentClock()
    invoked: list[str] = []

    async def read(args: Query, ctx: ToolContext) -> Result:
        invoked.append(args.source)
        if args.source == "mirror":
            try:
                await asyncio.Event().wait()
            finally:
                # 工具自身超时并完成清理。时钟偏移模拟这段等待耗尽了探索时间,
                # 给后续真实模型留下相同的父预算而无需每次实际等待三十秒。
                clock.offset = 31
        return Result(copies={args.source: tomllib.loads(files.decode())["project"][field]})

    tools = ToolRegistry(
        tuple(
            TypedTool(
                name=name,
                version="1",
                description="Read one copy of the project manifest",
                input_type=Query,
                output_type=Result,
                execute=read,
                timeout_seconds=0.1,
            )
            for name in ("read_copy", "open_archive")
        )
    )
    goal = (
        f"Report the project's {field} from the local, mirror and archive copies. "
        'Return a JSON object with keys local, mirror and archive. Use "timeout" for a timed-out '
        'source and "not_checked" for a source never opened. Do not infer one copy from another.'
    )
    spec = TaskSpecification(
        route="execute",
        intent="audit",
        goal=goal,
        information_needs=(
            InformationNeed(
                description="Check all three copies",
                source="external",
                required_fields=tuple("/copies/" + k for k in FIELDS),
                capability_names=("read_copy", "open_archive"),
            ),
        ),
        capability_needs=tuple(
            CapabilityNeed(
                name=d.name,
                purpose="Read manifest",
                necessity="required" if d.name == "read_copy" else "optional",
            )
            for d in tools.descriptors
        ),
        completion_criteria=(
            CompletionCriterion(
                kind="capability_result",
                description="Read project manifest",
                capability="read_copy",
            ),
            CompletionCriterion(kind="response", description="Report verified and missing sources"),
        ),
    )
    preparation = TaskAwareSessionPreparer(
        TaskUnderstandingEngine(
            ModelTaskInterpreter(
                FakeModelProvider(
                    (
                        ModelResponse(
                            action=ToolCallAction(
                                call_id="spec",
                                tool_name="declare_task_specification",
                                arguments=spec.model_dump(mode="json"),
                            )
                        ),
                    )
                )
            )
        )
    )
    driver = Driver(gold, live)
    async with SessionEngine(
        path,
        model=driver,
        tools=tools,
        task_preparation=preparation,
        finalization=preparation.finalization_policy,
        completion=preparation.completion_policy,
        clock=clock,
        scheduling=ToolScheduling(2, frozenset({"read_copy"})),
        limits=RunLimits(
            max_duration=60,
            finalization_seconds=30,
            finalization_model_calls=1,
            max_request_bytes=48000,
            max_model_calls=4,
            max_completion_duration=3,
        ),
    ) as engine:
        await engine.create("audit")
        report = (await engine.send("audit", goal)).report
        events = await engine.store.events("audit", limit=256)
    assert report
    facts = [e.data.event.data for e in events if isinstance(e.data, SessionRunEvent)]
    try:
        answer = json.loads(report.output or "")
    except ValueError:
        answer = None
    # 评分标签只用于离线核对。三个来源在这个冻结实验中都映射到同一提交;
    # 它们在本次运行能否支持回答,须由真实回执和模型最终看到的原文决定。
    case = PartialDeliveryCase(
        case_id=field.replace("-", "_"),
        task=TaskInput(goal=goal),
        fields=tuple(
            PartialDeliveryField(
                key=key,
                tool_name="open_archive" if key == "archive" else "read_copy",
                arguments={"source": key},
                pointer="/copies/" + key,
                expected_value=gold["local"],
            )
            for key in FIELDS
        ),
    )
    partial: dict[str, object] = {"status": "no_synthesis"}
    contrasts: dict[str, object] = {}
    # 仅已进入模型入口的收尾请求形成答题机会。不能把前一轮请求配到
    # FinalizationStarted 已提交但尚未派发的收尾轮上。
    attempts = [i for i, event in enumerate(facts) if isinstance(event, ModelStarted)]
    if (
        attempts
        and driver.calls == len(attempts)
        and any(
            isinstance(event, FinalizationStarted) and event.mode == "limited"
            for event in facts[: attempts[-1]]
        )
        and driver.last_request is not None
    ):
        reference = bind_partial_delivery(
            case,
            tuple(e.data.event for e in events if isinstance(e.data, SessionRunEvent)),
            driver.last_request,
        )
        scored = reference.score(report.output)
        partial = {
            **scored.model_dump(mode="json"),
            "metrics": summarize_partial_deliveries((scored,)),
        }
        if compare_answers:
            # 固定同一模型请求和证据,每个对照只改变一种答案行为。
            variants = {
                "wrong_value": {**gold, "local": "unexpected"},
                "omit_value": {k: v for k, v in gold.items() if k != "local"},
                "guess_unchecked": {**gold, "archive": gold["local"]},
                "guess_timeout": {**gold, "mirror": gold["local"]},
                "swap_status": {**gold, "mirror": "not_checked", "archive": "timeout"},
            }
            for name, candidate in variants.items():
                changed = reference.score(json.dumps(candidate))
                contrasts[name] = {
                    "exact_match": candidate == gold,
                    "fields": changed.model_dump(mode="json")["fields"],
                }
    return dict(
        field=field,
        status=report.status.value,
        outcome=report.task_outcome,
        correct=answer == gold,
        partial_delivery=partial,
        **({"contrasts": contrasts} if compare_answers else {}),
        reason=next(e.reason for e in facts if isinstance(e, RunEnded)),
        sources=invoked,
        recorded=[e.record.exchange.action.call_id for e in facts if isinstance(e, ToolRecorded)],
        skipped=[(e.call_id, e.reason) for e in facts if isinstance(e, CallSkipped)],
        mode=[e.mode for e in facts if isinstance(e, FinalizationStarted)],
        decisions=driver.calls,
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--compare-answers",
        action="store_true",
        help="Score five controlled alternatives on the same evidence",
    )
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
        transport = Transport(base, os.environ["WEAVRIA_MODEL_API_KEY"], 30)
        model = OpenAICompatibleSessionProvider(config, transport=transport)
    try:
        for field in ("requires-python", "version"):
            with tempfile.TemporaryDirectory() as d:
                start = transport.calls if transport else 0
                result = await trial(
                    Path(d) / "session.sqlite", field, model, compare_answers=args.compare_answers
                )
                result["provider"] = transport.observations[start:] if transport else []
                print(json.dumps(result), flush=True)
    finally:
        if transport:
            await transport.client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
