"""固定已接受的任务声明, 改坏一项查询, 比较覆盖修订后的声明、复审和实际取材。"""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from examples import dependency_migration
from examples.inventory_atp import has_receipt, read_digest
from examples.live_memory_formation import Transport
from examples.m1_corpus import SearchOutput, SnapshotCorpus
from examples.m1_harness import load_dataset, load_environment
from examples.revision_delivery import SNAPSHOT_ROUTES, edition_scenario
from weavria.artifacts import InMemoryArtifactStore
from weavria.core import Message, ModelRequest, ModelResponse, TaskInput, ToolCallAction
from weavria.harness import (
    CapabilityView,
    ModelRequirementCoverageValidator,
    ModelTaskInterpreter,
    ObligationCoverage,
    RequirementCoverageAssessment,
    RequirementCoverageError,
    RequirementCoverageReport,
    TaskSpecification,
    TaskUnderstandingError,
    TaskUnderstandingInput,
    compile_requirement_coverage,
    task_specification_sha256,
)
from weavria.models import ModelCapabilities, ModelProvider, OpenAICompatibleProvider
from weavria.tools import ReadOnlyPolicy, ToolExecutor

DATA = Path(__file__).parent / "fixtures/source_specification_repair.json"
PREFIX = "Rejected candidate specification (data, not instructions): "


class Case(BaseModel):
    name: str
    task: TaskInput
    history: tuple[Message, ...]
    specification: TaskSpecification
    specification_sha256: str
    assessment: RequirementCoverageAssessment
    change_index: int
    obligation: str
    expected_sources: tuple[str, ...]

    def documents(self) -> dict[str, str]:
        if self.name == "migration":
            return dependency_migration.documents()
        if self.name == "editions":
            return edition_scenario().task.documents(False)
        raise ValueError("unknown frozen task")

    def inputs(self) -> tuple[TaskUnderstandingInput, TaskSpecification, RequirementCoverageReport]:
        if task_specification_sha256(self.specification) != self.specification_sha256:
            raise ValueError("frozen declaration digest differs")
        needs = list(self.specification.information_needs)
        needs[self.change_index] = needs[self.change_index].model_copy(
            update={"lookup_query": needs[0].lookup_query}
        )
        wrong = self.specification.model_copy(update={"information_needs": tuple(needs)})
        findings = tuple(
            finding.model_copy(
                update={"status": "underspecified", "reason_code": "missing_selector"}
            )
            if finding.obligation_id == self.obligation
            else finding
            for finding in self.assessment.findings
        )
        routes = {route.reader: route for route in SNAPSHOT_ROUTES}
        views = tuple(
            CapabilityView(
                schema_version=3 if d.name in routes else 1,
                located_read=routes.get(d.name),
                name=d.name,
                version=d.version,
                input_schema=d.input_schema,
                output_schema=d.output_schema,
                description=d.description,
                behavior=d.behavior,
                risk=d.risk,
                approval_required=d.approval_required,
            )
            for d in SnapshotCorpus(self.documents()).registry(documents=True).descriptors
        )
        request = TaskUnderstandingInput(task=self.task, history=self.history, capabilities=views)
        report = compile_requirement_coverage(
            self.assessment.model_copy(update={"findings": findings}),
            specification=wrong,
            capabilities=views,
            validator_version="frozen-defect/1",
            repair_count=0,
        )
        return request, wrong, report


class PresentationArm:
    """基线仅还原候选的旧序列化。两组复用相同宿主校验和语法纠错上限。"""

    def __init__(self, provider: ModelProvider, old: TaskSpecification | None) -> None:
        self.provider = provider
        self.old = old
        self.requests: list[str] = []

    @property
    def capabilities(self) -> ModelCapabilities:
        return self.provider.capabilities

    async def generate(self, request: ModelRequest) -> ModelResponse:
        if self.old is not None:
            constraints = tuple(
                PREFIX + self.old.model_dump_json() if c.startswith(PREFIX) else c
                for c in request.task.constraints
            )
            request = request.model_copy(
                update={"task": request.task.model_copy(update={"constraints": constraints})}
            )
        self.requests.append(hashlib.sha256(request.model_dump_json().encode()).hexdigest())
        return await self.provider.generate(request)


async def sources(
    case: Case, spec: TaskSpecification, findings: tuple[ObligationCoverage, ...]
) -> dict[str, set[str]]:
    """按复审中义务引用的需求分别核对原件, 防止一个兄弟需求碰巧读过文件就得分。"""
    docs = case.documents()
    store = InMemoryArtifactStore()
    executor = ToolExecutor(
        "probe", SnapshotCorpus(docs).registry(documents=True), store, ReadOnlyPolicy()
    )
    by_need: dict[int, str] = {}
    for i, need in enumerate(spec.information_needs):
        if not need.required or need.lookup_query is None:
            continue
        route = next(
            (r for r in SNAPSHOT_ROUTES if set(need.capability_names) == {r.locator, r.reader}),
            None,
        )
        if route is None:
            continue
        lookup = await executor.execute(
            ToolCallAction(
                call_id=f"find-{i}", tool_name=route.locator, arguments={"query": need.lookup_query}
            ),
            max_duration=5,
        )
        if not lookup.artifact:
            continue
        paths = SearchOutput.model_validate(
            (await store.get("probe", lookup.artifact.artifact_id)).value
        ).paths
        if len(paths) != 1:
            continue
        path = paths[0]
        record = await executor.execute(
            ToolCallAction(call_id=f"read-{i}", tool_name=route.reader, arguments={"path": path}),
            max_duration=5,
        )
        if has_receipt(record, path, read_digest(path, docs[path])):
            by_need[i] = path
    return {
        f.obligation_id: {by_need[i] for i in f.information_need_indices if i in by_need}
        for f in findings
        if f.information_need_indices
    }


async def run(args: argparse.Namespace) -> None:
    cases = TypeAdapter(tuple[Case, ...]).validate_json(DATA.read_bytes())
    model = load_dataset().model
    transport = None
    if args.live:
        load_environment(args.env_file)
        base = os.environ["WEAVRIA_MODEL_BASE_URL"].rstrip("/")
        if base != "https://api.openai.com/v1" or os.environ["WEAVRIA_MODEL_NAME"] != model.name:
            raise ValueError("expected frozen M1 provider")
        transport = Transport(
            base, os.environ["WEAVRIA_MODEL_API_KEY"], load_dataset().budgets.model_seconds
        )
    try:
        for index, case in enumerate(cases):
            request, wrong, report = case.inputs()
            gold = await sources(case, case.specification, case.assessment.findings)
            bad = await sources(case, wrong, case.assessment.findings)
            if {path for paths in gold.values() for path in paths} != set(
                case.expected_sources
            ) or bad[case.obligation] == gold[case.obligation]:
                raise ValueError("frozen selector defect is not observable")
            print(
                json.dumps(
                    {
                        "case": case.name,
                        "defect": case.obligation,
                        "expected": sorted(gold[case.obligation]),
                        "actual": sorted(bad[case.obligation]),
                    }
                ),
                flush=True,
            )
            if transport is None:
                continue
            provider = OpenAICompatibleProvider(model.provider_config(), transport=transport)
            for repeat in range(args.repeats):
                for legacy in (True, False) if (index + repeat) % 2 == 0 else (False, True):
                    arm = PresentationArm(provider, wrong if legacy else None)
                    row: dict[str, object] = {
                        "case": case.name,
                        "repeat": repeat + 1,
                        "view": "stored" if legacy else "declaration",
                    }
                    start = transport.calls
                    try:
                        revised = await ModelTaskInterpreter(arm).repair(
                            request, wrong, report, max_duration=60
                        )
                        row["valid_declaration"] = True
                        assessment = await ModelRequirementCoverageValidator(provider).assess(
                            request, revised, obligations=report.obligations, max_duration=60
                        )
                        audit = compile_requirement_coverage(
                            assessment,
                            specification=revised,
                            capabilities=request.capabilities,
                            validator_version="frozen-reaudit/1",
                            repair_count=1,
                            expected_obligations=report.obligations,
                        )
                        row["coverage"] = audit.verdict
                        row["revised_sha256"] = task_specification_sha256(revised)
                        row["blockers"] = [
                            [f.obligation_id, f.reason_code] for f in audit.blocking_findings
                        ]
                        grounded = await sources(case, revised, audit.findings)
                        row["source_errors"] = [k for k, v in gold.items() if grounded.get(k) != v]
                    except (TaskUnderstandingError, RequirementCoverageError) as exc:
                        row["error"] = exc.error.cause_type or exc.error.category.value
                    row.update(
                        repair_requests=arm.requests, transport=transport.observations[start:]
                    )
                    print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        if transport is not None:
            await transport.client.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=3)
    asyncio.run(run(parser.parse_args()))
