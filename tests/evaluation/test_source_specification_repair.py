"""修订样本、续接中的目录变化与校验反馈, 均经模型解释器的正常入口。"""

import json

import pytest
from pydantic import JsonValue, TypeAdapter

from examples.source_specification_repair import DATA, PREFIX, Case, sources
from weavria.core import ModelRequest, ModelResponse, ToolCallAction
from weavria.harness import (
    EvidenceSurface,
    EvidenceTargetRule,
    InformationNeed,
    ModelTaskInterpreter,
    TaskUnderstandingError,
)
from weavria.models import FakeModelProvider, ModelCapabilities


class EditQuery:
    capabilities = ModelCapabilities(tool_calls=True)

    def __init__(self, case: Case) -> None:
        self.case = case
        self.requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        data = json.loads(
            next(c.removeprefix(PREFIX) for c in request.task.constraints if c.startswith(PREFIX))
        )
        for n in data["information_needs"]:
            assert "lookup_query" not in n and "schema_version" not in n
            assert n["capability_names"] == ["search_snapshot", "read_document"]
            assert n["required_fields"] == ["/paths", "/text"]
        # 只改被点名的查询。其余需求按模型看到的格式原样交回, 检查能恢复同一份规范声明。
        i = self.case.change_index
        data["information_needs"][i]["located_source"]["query"] = (
            self.case.specification.information_needs[i].lookup_query
        )
        return ModelResponse(
            action=ToolCallAction(
                call_id="repair",
                tool_name="repair_task_specification",
                arguments={
                    k: data[k]
                    for k in ("information_needs", "capability_needs", "completion_criteria")
                },
            )
        )


@pytest.mark.parametrize(
    "case",
    TypeAdapter(tuple[Case, ...]).validate_json(DATA.read_bytes()),
    ids=lambda case: case.name,
)
async def test_one_query_edit_survives_rebinding_and_restores_obligation_sources(
    case: Case,
) -> None:
    request, wrong, report = case.inputs()
    provider = EditQuery(case)
    before = wrong.model_dump_json()
    result = await ModelTaskInterpreter(provider).repair(request, wrong, report, max_duration=2)
    assert wrong.model_dump_json() == before and result == case.specification
    assert len(provider.requests) == 1
    gold = await sources(case, result, case.assessment.findings)
    assert (
        gold[case.obligation]
        != (await sources(case, wrong, case.assessment.findings))[case.obligation]
    )


@pytest.mark.parametrize("hidden", [None, "read_document", "search_snapshot"])
async def test_continuation_respects_current_catalogue_and_time_vocabulary(
    hidden: str | None,
) -> None:
    case = TypeAdapter(tuple[Case, ...]).validate_json(DATA.read_bytes())[0]
    request, prior, _ = case.inputs()
    located = prior.information_needs
    prior = prior.model_copy(
        update={
            "information_needs": (
                *located,
                InformationNeed(
                    description="clock",
                    source="external",
                    freshness="current",
                    capability_names=("read_document",),
                ),
                InformationNeed(description="background", source="available_context"),
            )
        }
    )
    # 另一项可见能力使用 material 声明, 因而全目录的时间条件都走模型输入词汇。
    caps = list(request.capabilities)
    locator = next(i for i, c in enumerate(caps) if c.name == "search_snapshot")
    caps[locator] = caps[locator].model_copy(
        update={
            "evidence_profile_version": "fixture/1",
            "evidence_surfaces": (
                EvidenceSurface(
                    schema_version=3,
                    acquisition="material",
                    surface_id="fixture.paths",
                    description="test surface",
                    required_fields=("/paths",),
                    target_rules=(
                        EvidenceTargetRule(
                            key="source", input_pointer="/query", output_pointer="/paths"
                        ),
                    ),
                ),
            ),
        }
    )
    request = request.model_copy(
        update={
            "prior_specification": prior,
            "capabilities": tuple(c for c in caps if c.name != hidden),
        }
    )
    response = ModelResponse(
        action=ToolCallAction(
            call_id="one",
            tool_name="declare_task_specification",
            arguments={
                "route": "direct",
                "intent": "answer",
                "goal": "answer",
                "completion_criteria": [{"kind": "response", "description": "answer"}],
            },
        )
    )
    provider = FakeModelProvider((response,))
    await ModelTaskInterpreter(provider).interpret(request, max_duration=2)
    constraint = next(
        c
        for c in provider.requests[0].task.constraints
        if c.startswith("Accepted prior interpretation")
    )
    needs = json.loads(constraint.split("): ", 1)[1])["information_needs"]
    if hidden == "search_snapshot":
        assert all("time_requirement" not in n and "freshness" in n for n in needs)
    else:
        assert [n["time_requirement"] for n in needs] == [
            *("stable_or_named_edition" for _ in located),
            "independent_wall_clock_recency",
            "not_applicable",
        ]
        assert all("freshness" not in n for n in needs)
    if hidden:
        assert all("located_source" not in n and n["lookup_query"] for n in needs[: len(located)])
    else:
        assert [n["located_source"]["query"] for n in needs[: len(located)]] == [
            n.lookup_query for n in located
        ]


@pytest.mark.parametrize("nested", [False, True])
async def test_invalid_mixed_declaration_reports_only_host_position_and_rule(nested: bool) -> None:
    case = TypeAdapter(tuple[Case, ...]).validate_json(DATA.read_bytes())[0]
    request, original, _ = case.inputs()
    data = original.model_dump(mode="json")
    data["information_needs"][1]["located_source"] = {
        "reader": "read_document",
        "query": "PRIVATE-QUERY",
    }
    args: dict[str, JsonValue] = {"action_proposal": data} if nested else data
    invalid = ModelResponse(
        action=ToolCallAction(call_id="bad", tool_name="declare_task_specification", arguments=args)
    )
    provider = FakeModelProvider((invalid, invalid))
    with pytest.raises(TaskUnderstandingError) as caught:
        await ModelTaskInterpreter(provider).interpret(request, max_duration=2)
    path = ("action_proposal." if nested else "") + "information_needs.1.located_source"
    assert caught.value.error.cause_type == f"LocatedSource:{path}:derived_fields"
    assert "PRIVATE-QUERY" not in str(caught.value.attempts)
    feedback = json.loads(provider.requests[1].task.constraints[-1].split("): ", 1)[1])
    assert path in feedback["validation"] and "omit lookup_query" in feedback["validation"]
