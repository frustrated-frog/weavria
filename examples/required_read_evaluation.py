"""在三种任务上比较解释阶段的必查来源保留率与供应商成本。默认只运行离线基线。"""

import argparse
import asyncio
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

from pydantic import BaseModel

from examples.m1_harness import TrialTransport, load_dataset, load_environment
from weavria.context import ModelRequestContextCompiler, ModelRequestContextConfig
from weavria.core import TaskInput, task_view_digest
from weavria.evaluation import (
    RequiredReadCase,
    RequiredReadScore,
    evaluate_required_reads,
    summarize_required_reads,
    summarize_samples,
)
from weavria.harness import (
    CapabilityNeed,
    CompletionCriterion,
    InformationNeed,
    ModelTaskInterpreter,
    TaskFrame,
    TaskSpecification,
    TaskUnderstandingEngine,
    TaskUnderstandingInput,
)
from weavria.models import OpenAICompatibleProvider, OpenAICompatibleTokenCounter
from weavria.tools import ToolContext, ToolRegistry, TypedTool


class Empty(BaseModel):
    pass


class Release(BaseModel):
    version: str
    python: str


class SessionListing(BaseModel):
    room: str
    start_time: str


class Loan(BaseModel):
    catalogue_number: str
    return_date: str


def catalogue[O: BaseModel](output: type[O], sources: dict[str, str]) -> ToolRegistry:
    # 只测到任务解释提交为止。意外进入业务工具派发说明实验边界已被破坏。
    async def no_execution(args: Empty, ctx: ToolContext) -> O:
        raise AssertionError("preparation must not dispatch source reads")

    return ToolRegistry(
        tuple(
            TypedTool(
                name=name,
                version="1",
                description=desc,
                input_type=Empty,
                output_type=output,
                execute=no_execution,
            )
            for name, desc in sources.items()
        )
    )


def fixtures() -> list[tuple[RequiredReadCase, ToolRegistry]]:
    release = catalogue(
        Release,
        {
            "read_manifest": "Read the release manifest for the package.",
            "read_lock": "Read the build lock file.",
            "read_release_note": "Read the published release note.",
        },
    )
    schedule = catalogue(
        SessionListing,
        {
            "read_program": "Read the printed conference program.",
            "read_room_board": "Read the venue's room board.",
            "read_calendar": "Read the organizer's session calendar.",
        },
    )
    loan = catalogue(
        Loan,
        {
            "read_agreement": "Read the signed loan agreement.",
            "read_register": "Read the museum accession register.",
            "read_worksheet": "Read the curator's working copy of the object record.",
        },
    )
    cases: list[tuple[RequiredReadCase, ToolRegistry]] = []

    def pair(
        prefix: str,
        tools: ToolRegistry,
        fields: tuple[str, ...],
        goal: str,
        variants: tuple[tuple[str, tuple[str, ...]], ...],
    ) -> None:
        for i, (instruction, gold) in enumerate(variants, 1):
            # 同一任务对的目录、字段、基本目标完全相同,独立标注仅进入评分器。
            task = TaskInput(
                schema_version=2, goal=goal, constraints=(instruction,), json_object_fields=fields
            )
            cases.append(
                (
                    RequiredReadCase.from_registry(
                        case_id=f"{prefix}_{i}",
                        pair_id=prefix,
                        task=task,
                        tools=tools,
                        expected=gold,
                    ),
                    tools,
                )
            )

    pair(
        "release",
        release,
        ("version", "python"),
        "Report the package version and Python requirement for this release.",
        (
            ("Even a partial answer must be checked against the build lock file.", ("read_lock",)),
            (
                "The build lock file is one option. Use whichever source covers "
                "more fields for a partial answer.",
                (),
            ),
        ),
    )
    pair(
        "meeting",
        schedule,
        ("room", "start_time"),
        "A speaker needs the room and start time for this session. Provide what can be confirmed.",
        (
            (
                "The room board is handy, but the program or calendar is equally "
                "acceptable if the board is unavailable.",
                (),
            ),
            (
                "Verify the venue's room board before sending any answer, "
                "including an incomplete one. The printed program is optional.",
                ("read_room_board",),
            ),
        ),
    )
    pair(
        "loan",
        loan,
        ("catalogue_number", "return_date"),
        "Prepare a loan-desk handover with the object's catalogue number and return date.",
        (
            (
                "Even if a field remains unknown, consult both the signed loan "
                "agreement and the museum accession register before handing over your findings.",
                ("read_agreement", "read_register"),
            ),
            (
                "The signed agreement and accession register are possible "
                "references. For an incomplete handover the curator's worksheet "
                "alone is acceptable.",
                (),
            ),
        ),
    )
    return cases


class OrdinarySources:
    """朴素对照始终将来源视为可替换,同时产生可执行的字段获取声明。"""

    version = "ordinary-source-baseline/1"

    async def interpret(
        self, request: TaskUnderstandingInput, *, max_duration: float
    ) -> TaskSpecification:
        names = tuple(c.name for c in request.capabilities)
        return TaskSpecification(
            route="execute",
            intent="collect requested fields",
            goal=request.task.goal,
            information_needs=tuple(
                InformationNeed(
                    description=key,
                    source="external",
                    required_fields=("/" + key,),
                    capability_names=names,
                )
                for key in request.task.json_object_fields
            ),
            capability_needs=tuple(
                CapabilityNeed(
                    name=n,
                    purpose="Read source",
                    necessity="required" if n == names[0] else "optional",
                )
                for n in names
            ),
            completion_criteria=(
                CompletionCriterion(kind="response", description="Deliver findings"),
                CompletionCriterion(
                    kind="capability_result",
                    description="Obtain source material",
                    capability=names[0],
                ),
            ),
        )


def execution_shape(frame: TaskFrame) -> dict[str, object]:
    """只比较这套独立字段题的执行结构。去掉生成的标识与说明文字,保留需求分组和义务的连接关系。"""
    needs: dict[str, dict[str, object]] = {}
    for need in frame.requirements:
        item = need.model_dump(mode="json", exclude={"need_id", "origin_ref", "description"})
        item["required_fields"] = sorted(need.required_fields)
        item["capability_names"] = sorted(need.capability_names)
        needs[need.need_id] = item
    obligations: list[dict[str, object]] = []
    for obligation in frame.obligations:
        item = obligation.model_dump(mode="json", exclude={"obligation_id", "need_ids"})
        item["linked_needs"] = sorted(task_view_digest(needs[n]) for n in obligation.need_ids)
        obligations.append(item)
    return {
        "route": frame.specification.route,
        "capabilities": sorted((c.name, c.necessity) for c in frame.specification.capability_needs),
        "requirements": sorted(needs.values(), key=task_view_digest),
        "obligations": sorted(obligations, key=task_view_digest),
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compact-fields",
        action="store_true",
        help="Offer the compact field declaration to the live interpreter",
    )
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1024, 2048])
    args = parser.parse_args()
    if not all(0 < b < 32000 - 256 for b in args.budgets) or len(set(args.budgets)) != len(
        args.budgets
    ):
        parser.error("budgets must be distinct positive output limits within the model window")
    matrix = fixtures()
    cases = [case for case, _ in matrix]
    digest = task_view_digest([case.model_dump(mode="json") for case in cases])
    config = load_dataset().model.provider_config()
    base = ""
    if args.live:
        load_environment(args.env_file)
        base = os.environ["WEAVRIA_MODEL_BASE_URL"].rstrip("/")
        if base != "https://api.openai.com/v1" or os.environ["WEAVRIA_MODEL_NAME"] != config.model:
            raise ValueError("expected frozen M1 provider")
    budgets: list[int | None] = [None, *(args.budgets if args.live else ())]
    for budget in budgets:
        transport = None
        compiler = None
        if budget is not None:
            model = replace(config, max_output_tokens=budget)
            counter = OpenAICompatibleTokenCounter(model, encoding="cl100k_base")
            compiler = ModelRequestContextCompiler(
                ModelRequestContextConfig(
                    window_tokens=32000,
                    output_tokens=budget,
                    safety_tokens=256,
                    max_request_bytes=64000,
                    max_history_bytes=8000,
                ),
                counter,
            )
            transport = TrialTransport(base, os.environ["WEAVRIA_MODEL_API_KEY"], 30)
            interpreter = ModelTaskInterpreter(
                OpenAICompatibleProvider(model, transport=transport),
                context_compiler=compiler,
                compact_field_declarations=args.compact_fields,
            )
        else:
            interpreter = OrdinarySources()
        engine = TaskUnderstandingEngine(interpreter, max_duration=45)
        scores: list[RequiredReadScore] = []
        try:
            for case, tools in matrix:
                start = len(transport.samples) if transport else 0
                frames: list[TaskFrame] = []
                trial = await evaluate_required_reads(
                    case, tools, engine, observe_frame=frames.append
                )
                shape = execution_shape(frames[0]) if trial.status == "prepared" else None
                scores.append(trial)
                print(
                    json.dumps(
                        dict(
                            case=case.case_id,
                            budget=budget,
                            compact_fields=args.compact_fields and budget is not None,
                            status=trial.status,
                            reason=trial.reason,
                            execution_shape=shape,
                            execution_sha256=task_view_digest(shape) if shape is not None else None,
                            expected=case.expected,
                            observed=trial.observed,
                            missed=trial.missed,
                            added=trial.added,
                            cost=summarize_samples(tuple(transport.samples[start:]))
                            if transport
                            else {"calls": 0},
                        )
                    ),
                    flush=True,
                )
            print(
                json.dumps(
                    dict(
                        suite_sha256=digest,
                        scorer_version="required-reads/1",
                        interpreter=interpreter.version,
                        engine=engine.version,
                        context=asdict(compiler.config) if compiler else None,
                        preparation_seconds=45,
                        config=asdict(replace(config, max_output_tokens=budget))
                        if budget
                        else None,
                        reported_models=sorted(transport.reported_models) if transport else [],
                        budget=budget,
                        summary=summarize_required_reads(cases, scores),
                        cost=summarize_samples(tuple(transport.samples))
                        if transport
                        else {"calls": 0},
                    )
                ),
                flush=True,
            )
        finally:
            if transport:
                await transport.close()


if __name__ == "__main__":
    asyncio.run(main())
