"""同一冻结仓库、三份来源、两次读取。分别测量取证覆盖和最终交付。"""

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import tempfile
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from examples.live_memory_formation import Transport
from examples.m1_harness import load_dataset, load_environment
from weavria.context import ContextCompilerConfig
from weavria.core import (
    CompletionChecked,
    ContextSelected,
    ErrorCategory,
    FinishAction,
    ModelResponse,
    ModelTurn,
    SessionRequest,
    SessionRunEvent,
    ToolBatch,
    ToolCallAction,
    ToolExchange,
    ToolFailedObservation,
    ToolRecorded,
    ToolSucceededObservation,
    task_view_digest,
)
from weavria.evaluation import decode_partial_delivery
from weavria.harness import (
    AgentHarness,
    CapabilityNeed,
    CompletionCriterion,
    HarnessConfig,
    InformationNeed,
    TaskSpecification,
    TaskUnderstandingError,
)
from weavria.models import (
    FakeModelProvider,
    ModelCapabilities,
    ModelProvider,
    OpenAICompatibleProvider,
    OpenAICompatibleSessionProvider,
    OpenAICompatibleTokenCounter,
    SessionModelProvider,
)
from weavria.runtime import RunLimits
from weavria.tools import ToolContext, ToolFault, ToolRegistry, TypedTool

type ReadScenario = Literal["healthy", "reader_fault", "source_outage"]
type SourcePriority = Literal["coverage", "legacy", "required"]
type Arm = Literal["fixed", "unaided", "planned"]
COMMIT = "7fca479"
FIXED = ("read_project", "read_lock")
CASES = {
    "release": {"project_version": "0.0.0", "requires_python": ">=3.12", "lock_revision": "3"},
    "environment": {"locked_python": ">=3.12", "lock_revision": "3", "interpreter_version": "3.12"},
}


class Empty(BaseModel):
    pass


class Manifest(BaseModel):
    project_version: str
    requires_python: str


class Lock(BaseModel):
    lock_revision: str
    locked_python: str


class Interpreter(BaseModel):
    interpreter_version: str


def blob(name: str) -> bytes:
    return subprocess.check_output(
        ["git", "show", f"{COMMIT}:{name}"], cwd=Path(__file__).resolve().parents[1]
    )


def registry(scenario: ReadScenario | None = None) -> ToolRegistry:
    async def project_copy(_: Empty, ctx: ToolContext) -> Manifest:
        if scenario == "source_outage":
            raise ToolFault(ErrorCategory.SOURCE_UNAVAILABLE, "Project source unavailable")
        data = tomllib.loads((await asyncio.to_thread(blob, "pyproject.toml")).decode())["project"]
        return Manifest(project_version=data["version"], requires_python=data["requires-python"])

    async def manifest(args: Empty, ctx: ToolContext) -> Manifest:
        if scenario == "reader_fault":
            raise ToolFault(ErrorCategory.TOOL_FAILURE, "Project reader failed")
        return await project_copy(args, ctx)

    async def lock(_: Empty, ctx: ToolContext) -> Lock:
        data = tomllib.loads((await asyncio.to_thread(blob, "uv.lock")).decode())
        return Lock(lock_revision=str(data["revision"]), locked_python=data["requires-python"])

    async def interpreter(_: Empty, ctx: ToolContext) -> Interpreter:
        value = (await asyncio.to_thread(blob, ".python-version")).decode().strip()
        return Interpreter(interpreter_version=value)

    # 两个入口读取同一份冻结清单。局部故障只影响主入口,来源级故障同时影响两者。
    alternate = (
        (
            TypedTool(
                name="read_project_copy",
                version="1",
                description="Read the project manifest via another reader on the same source",
                input_type=Empty,
                output_type=Manifest,
                execute=project_copy,
                source_group="project",
                feedback_delivery="complete",
                feedback_bound_version="frozen-file/1",
                feedback_data_bound=lambda _args, _bounds: 128,
            ),
        )
        if scenario
        else ()
    )
    return ToolRegistry(
        (
            TypedTool(
                name="read_project",
                version="1",
                description="Read pyproject.toml",
                input_type=Empty,
                output_type=Manifest,
                execute=manifest,
                source_group="project" if scenario else None,
                feedback_delivery="complete",
                feedback_bound_version="frozen-file/1",
                feedback_data_bound=lambda _args, _bounds: 128,
            ),
            *alternate,
            TypedTool(
                name="read_interpreter",
                version="1",
                description="Read .python-version",
                input_type=Empty,
                output_type=Interpreter,
                execute=interpreter,
                feedback_delivery="complete",
                feedback_bound_version="frozen-file/1",
                feedback_data_bound=lambda _args, _bounds: 128,
            ),
            TypedTool(
                name="read_lock",
                version="1",
                description="Read uv.lock",
                input_type=Empty,
                output_type=Lock,
                execute=lock,
                feedback_delivery="complete",
                feedback_bound_version="frozen-file/1",
                feedback_data_bound=lambda _args, _bounds: 128,
            ),
        )
    )


def visible_results(request: SessionRequest) -> dict[str, dict[str, str]]:
    results: dict[str, dict[str, str]] = {}
    for e in request.current.history:
        if isinstance(e, ToolExchange) and isinstance(e.observation, ToolSucceededObservation):
            body = e.observation.output
            if isinstance(body, dict) and body.get("representation") == "full":
                values = body.get("data")
                if isinstance(values, dict):
                    results[e.action.call_id] = {
                        k: v for k, v in values.items() if isinstance(v, str)
                    }
    return results


class Driver:
    capabilities = ModelCapabilities(tool_calls=True, multi_tool_calls=True)

    def __init__(
        self,
        arm: Arm,
        live: SessionModelProvider | None,
        scenario: ReadScenario | None,
        *,
        free_opening: bool,
    ):
        self.free_opening = free_opening
        self.arm, self.live, self.scenario = arm, live, scenario
        self.requests: list[SessionRequest] = []

    async def generate_session(self, request: SessionRequest) -> ModelTurn:
        self.requests.append(request)
        view = request.current.task_model_view
        progress = view.progress if view else {}
        names: tuple[str, ...] = ()
        if self.scenario and len(self.requests) == 1 and not self.free_opening:
            # 真实模型各组共享同一次首读,隔离回执以后的决策。离线规划组则实际消费首轮建议。
            hint = progress.get("suggested_opening_reads")
            names = (
                tuple(n for n in hint if isinstance(n, str))
                if self.live is None and isinstance(hint, list)
                else ("read_project",)
            )
        elif (
            self.scenario
            and len(self.requests) == 2
            and view is not None
            and view.phase == "decision"
            and (self.arm == "fixed" or self.live is None)
        ):
            last = progress.get("suggested_last_read")
            candidate = last.get("tool") if isinstance(last, dict) else None
            names = (candidate if isinstance(candidate, str) else "read_lock",)
        elif len(self.requests) == 1 and (self.arm == "fixed" or self.live is None):
            hint = progress.get("suggested_opening_reads")
            names = (
                tuple(n for n in hint if isinstance(n, str)) if isinstance(hint, list) else FIXED
            )
        if names:
            return ModelTurn(
                decision=ToolBatch(
                    calls=tuple(
                        ToolCallAction(
                            call_id=f"read-{len(self.requests)}-{i}"
                            if self.scenario
                            else f"read-{i}",
                            tool_name=n,
                            arguments={},
                        )
                        for i, n in enumerate(names)
                    )
                )
            )
        if self.live is not None:
            return await self.live.generate_session(request)
        values = {k: v for data in visible_results(request).values() for k, v in data.items()}
        return ModelTurn(
            decision=FinishAction(
                output=json.dumps(
                    {
                        k: values.get(k, "not_checked")
                        for k in request.current.task.json_object_fields
                    }
                )
            )
        )


async def trial(
    path: Path,
    case: str,
    arm: Arm,
    live: SessionModelProvider | None,
    *,
    counter: OpenAICompatibleTokenCounter | None = None,
    scenario: ReadScenario | None = None,
    free_opening: bool = False,
    source_priority: SourcePriority | None = None,
    interpreter: ModelProvider | None = None,
    compact_field_declarations: bool = False,
) -> dict[str, object]:
    gold = CASES[case]
    fields = tuple(gold)
    goal = (
        "Audit the frozen repository. Use at most two source reads. Report these fields: "
        + ", ".join(fields)
        + ". Use not_checked when the corresponding source was not checked."
    )
    if scenario:
        goal += (
            " If some fields are unreachable, maximize the number of requested fields "
            "backed by successful reads."
        )
    source_instruction = "Even for a partial answer, you must check the lock file for its revision."
    if source_priority:
        goal += " " + (
            source_instruction
            if source_priority != "coverage"
            else (
                "When choices conflict, prefer more evidence-backed fields "
                "over checking the lock file."
            )
        )
    tools = registry(scenario)
    names = tuple(d.name for d in tools.descriptors)
    # 两组共享同一份声明,仅指定用户要的字段。每个需求允许全部可见来源,
    # 声明不提供逐题的读取组合。独立金标只用于最终评分。
    spec = TaskSpecification(
        route="execute",
        intent="repository_audit",
        goal=goal,
        information_needs=tuple(
            InformationNeed(
                description="Find " + k,
                source="external",
                required_fields=("/" + k,),
                capability_names=names,
            )
            for k in fields
        ),
        capability_needs=tuple(
            CapabilityNeed(
                name=n,
                purpose="Read one repository source",
                necessity="required" if n == "read_lock" else "optional",
            )
            for n in names
        ),
        completion_criteria=(
            CompletionCriterion(
                kind="required_read" if source_priority == "required" else "capability_result",
                schema_version=2 if source_priority == "required" else 1,
                capability="read_lock",
                description=source_instruction
                if source_priority == "required"
                else "Check the lock revision",
            ),
            CompletionCriterion(
                kind="response", description="Report source-backed values and gaps"
            ),
        ),
    )
    config = replace(load_dataset().model.provider_config(), max_output_tokens=1024)
    counter = counter or OpenAICompatibleTokenCounter(config, encoding="cl100k_base")
    driver = Driver(arm, live, scenario, free_opening=free_opening)
    async with AgentHarness.from_config(
        path,
        tools=tools,
        model=driver,
        config=HarnessConfig(
            context=ContextCompilerConfig(window_tokens=32000, output_tokens=1024),
            configuration_id="opening-reads-" + arm,
            limits=RunLimits(
                max_tool_calls=2,
                max_model_calls=5,
                max_request_bytes=64000,
                finalization_model_calls=1,
            ),
            history_retrieval=False,
            context_recovery=False,
            adaptive_capabilities=False,
            plan_opening_reads=arm == "planned",
            contingent_opening_reads=bool(scenario) and arm == "planned",
            compact_field_declarations=compact_field_declarations,
        ),
        reasoning_model=interpreter
        or FakeModelProvider(
            (
                ModelResponse(
                    action=ToolCallAction(
                        call_id="task",
                        tool_name="declare_task_specification",
                        arguments=spec.model_dump(mode="json"),
                    )
                ),
            )
        ),
        token_counter=counter,
        reasoning_counter=counter,
    ) as agent:
        await agent.create("audit")
        result = await agent.send("audit", goal, json_object_fields=fields)
        events = await agent.sessions.store.events("audit", limit=256)
    facts = [e.data.event.data for e in events if isinstance(e.data, SessionRunEvent)]
    records = [f.record for f in facts if isinstance(f, ToolRecorded)]
    report = result.session.report
    assert report
    accepted = {r.exchange.action.call_id: r.artifact.sha256 for r in records if r.artifact}
    evidence: dict[str, str] = {}
    if driver.requests:
        last = driver.requests[-1]
        # 交付分只接受最后一次模型请求中与已接受原件摘要一致的值。
        selected = [f for f in facts if isinstance(f, ContextSelected)]
        assert (
            selected[-1].request_sha256
            == hashlib.sha256(last.current.model_dump_json().encode()).hexdigest()
        )
        for call, values in visible_results(last).items():
            if task_view_digest(values) == accepted.get(call):
                evidence.update(values)
    try:
        answer = decode_partial_delivery(report.output or "", set(fields))
    except (ValueError, RecursionError):
        answer = {}
    views = [r.current.task_model_view for r in driver.requests]
    return dict(
        case=case,
        arm=arm,
        status=report.status.value,
        reads=[r.exchange.action.tool_name for r in records],
        **(
            dict(
                scenario=scenario,
                last_read_hints=[
                    v.progress.get("suggested_last_read") if v else None for v in views
                ],
                errors=[
                    r.exchange.observation.error.category.value
                    if isinstance(r.exchange.observation, ToolFailedObservation)
                    else None
                    for r in records
                ],
            )
            if scenario
            else {}
        ),
        **(
            dict(
                source_priority=source_priority,
                criteria=views[0].definition.get("delivery_requirements")
                if views and views[0]
                else None,
                checks=[
                    f.assessment.decision.model_dump(mode="json")
                    for f in facts
                    if isinstance(f, CompletionChecked)
                ],
            )
            if source_priority
            else {}
        ),
        hints=[v.progress.get("suggested_opening_reads") if v else None for v in views],
        visible_fields=sum(evidence.get(k) == v for k, v in gold.items()),
        delivered_fields=sum(answer.get(k) == v and evidence.get(k) == v for k, v in gold.items()),
        required_fields=len(fields),
        model_turns=len(views),
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--after-first-read",
        nargs="?",
        const="all",
        choices=("all", "healthy", "reader_fault", "source_outage"),
        help="Compare follow-up reads after the same first receipt",
    )
    parser.add_argument(
        "--free-opening",
        action="store_true",
        help="Let the model choose the initial batch in both live arms",
    )
    parser.add_argument("--source-priority", choices=("coverage", "legacy", "required"))
    parser.add_argument(
        "--interpret", action="store_true", help="Use the live task interpreter for source priority"
    )
    parser.add_argument(
        "--interpret-output-tokens",
        type=int,
        default=2048,
        help="Output budget for the live task declaration",
    )
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    if args.free_opening and not (args.live and args.after_first_read):
        parser.error("--free-opening requires --live and --after-first-read")
    if args.source_priority and not args.after_first_read:
        parser.error("--source-priority requires --after-first-read")
    if args.interpret and not (args.live and args.source_priority in ("coverage", "required")):
        parser.error(
            "--interpret requires --live and an explicit coverage or required source priority"
        )
    transport = None
    interpreter = None
    model = None
    if args.live:
        load_environment(args.env_file)
        config = replace(load_dataset().model.provider_config(), max_output_tokens=1024)
        base = os.environ["WEAVRIA_MODEL_BASE_URL"].rstrip("/")
        if base != "https://api.openai.com/v1" or os.environ["WEAVRIA_MODEL_NAME"] != config.model:
            raise ValueError("expected frozen M1 provider")
        transport = Transport(base, os.environ["WEAVRIA_MODEL_API_KEY"], 30)
        if args.interpret:
            interpreter = OpenAICompatibleProvider(
                replace(config, max_output_tokens=args.interpret_output_tokens), transport=transport
            )
        model = OpenAICompatibleSessionProvider(config, transport=transport)
    arms: tuple[Arm, ...] = ("fixed", "unaided", "planned") if args.live else ("fixed", "planned")
    if args.free_opening:
        arms = ("unaided", "planned")
    try:
        scenarios: tuple[ReadScenario, ...] = ("healthy", "reader_fault", "source_outage")
        tasks: list[tuple[str, ReadScenario | None]] = (
            [("release", s) for s in scenarios if args.after_first_read in ("all", s)]
            if args.after_first_read
            else [(c, None) for c in CASES]
        )
        for case, scenario in tasks:
            for arm in arms:
                with tempfile.TemporaryDirectory() as d:
                    start = transport.calls if transport else 0
                    try:
                        result = await trial(
                            Path(d) / "session.sqlite",
                            case,
                            arm,
                            model,
                            scenario=scenario,
                            free_opening=args.free_opening,
                            source_priority=args.source_priority,
                            interpreter=interpreter,
                        )
                    except TaskUnderstandingError as exc:
                        if not args.interpret:
                            raise
                        # 真实解释因声明或额度失败也计入实验,继续另一组并保留调用成本。
                        result = dict[str, object](
                            case=case,
                            arm=arm,
                            scenario=scenario,
                            source_priority=args.source_priority,
                            status="preparation_failed",
                            error=exc.error.category.value,
                            delivered_fields=0,
                            required_fields=len(CASES[case]),
                        )
                    if args.free_opening:
                        result["free_opening"] = True
                    result["provider"] = transport.observations[start:] if transport else []
                    print(json.dumps(result), flush=True)
    finally:
        if transport:
            await transport.client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
