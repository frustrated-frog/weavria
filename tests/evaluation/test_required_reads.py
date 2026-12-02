"""固定来源金标与编译结果彼此独立,覆盖漏提、凭空新增与声明未生成的边界。"""

import asyncio

import pytest

from examples.required_read_evaluation import OrdinarySources, Release, catalogue, fixtures
from weavria.core import ModelOutputDiagnostic, ModelRequest, ModelResponse, task_view_digest
from weavria.evaluation import RequiredReadScore, evaluate_required_reads, summarize_required_reads
from weavria.harness import (
    CompletionCriterion,
    ModelTaskInterpreter,
    TaskSpecification,
    TaskUnderstandingEngine,
    TaskUnderstandingInput,
)
from weavria.models import ModelCapabilities, ModelOutputError


class MisboundSources(OrdinarySources):
    async def interpret(
        self, request: TaskUnderstandingInput, *, max_duration: float
    ) -> TaskSpecification:
        spec = await super().interpret(request, max_duration=max_duration)
        # 原文引文正确,工具也是目录成员,但模型把锁文件要求错误地绑定到发布说明。
        strict = CompletionCriterion(
            schema_version=2,
            kind="required_read",
            capability="read_release_note",
            description=request.task.constraints[0],
        )
        return spec.model_copy(update={"completion_criteria": (*spec.completion_criteria, strict)})


async def test_compiled_wrong_binding_counts_both_errors() -> None:
    case, tools = fixtures()[0]
    score = await evaluate_required_reads(case, tools, TaskUnderstandingEngine(MisboundSources()))
    assert score.status == "prepared" and score.observed == ("read_release_note",)
    assert score.missed == ("read_lock",) and score.added == ("read_release_note",)


async def test_timeout_and_cancel_do_not_become_source_omissions() -> None:
    class Slow(OrdinarySources):
        async def interpret(
            self, request: TaskUnderstandingInput, *, max_duration: float
        ) -> TaskSpecification:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
            raise AssertionError("unreachable")

    started, stopped = asyncio.Event(), asyncio.Event()
    case, tools = fixtures()[0]
    score = await evaluate_required_reads(
        case, tools, TaskUnderstandingEngine(Slow(), max_duration=0.03)
    )
    assert stopped.is_set() and score.status == "timeout" and score.missed is None
    started.clear()
    stopped.clear()
    pending = asyncio.create_task(
        evaluate_required_reads(case, tools, TaskUnderstandingEngine(Slow()))
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert stopped.is_set()


async def test_provider_truncation_is_not_an_empty_prediction() -> None:
    class Truncated:
        capabilities = ModelCapabilities(tool_calls=True)

        async def generate(self, request: ModelRequest) -> ModelResponse:
            raise ModelOutputError(
                "output limit",
                diagnostic=ModelOutputDiagnostic(
                    code="output_truncated", finish_reason="length", repairable=False
                ),
            )

    matrix = fixtures()
    case, tools = matrix[0]
    engine = TaskUnderstandingEngine(ModelTaskInterpreter(Truncated()))
    score = await evaluate_required_reads(case, tools, engine)
    assert score.status == "output_truncated" and score.observed is None and score.added is None
    with pytest.raises(ValueError, match="catalogue"):
        await evaluate_required_reads(case, matrix[-1][1], engine)


def test_suite_counts_unreached_labels_without_attributing_semantic_errors() -> None:
    cases = [c for c, _ in fixtures()]
    scores = [RequiredReadScore(case=c, status="prepared", observed=c.expected) for c in cases]
    # 借展有两个必查来源,只保留一个,再把可选工作表误报为必查。
    scores[4] = RequiredReadScore(
        case=cases[4], status="prepared", observed=("read_register", "read_worksheet")
    )
    scores[0] = RequiredReadScore(case=cases[0], status="output_truncated", observed=None)
    result = summarize_required_reads(cases, scores)
    assert result["retained"] == 2 and result["missed"] == 1 and result["unscored_expected"] == 1
    assert result["omission_rate"] == 1 / 3 and result["addition_rate"] == 1 / 12
    assert result["exact_cases"] == 4 and result["all_case_retention"] == 0.5
    assert result["contrast_pairs"] == {
        "release": "unscored",
        "meeting": "exact",
        "loan": "mismatch",
    }
    failed = [RequiredReadScore(case=c, status="preparation_failed", observed=None) for c in cases]
    empty = summarize_required_reads(cases, failed)
    assert empty["omission_rate"] is None and empty["addition_rate"] is None
    assert empty["all_case_retention"] == 0 and empty["exact_cases"] == 0
    for invalid in (
        scores[:-1],
        [*scores[:-1], scores[0]],
        [
            scores[0].model_copy(update={"case": cases[0].model_copy(update={"expected": ()})}),
            *scores[1:],
        ],
    ):
        with pytest.raises(ValueError, match="unchanged"):
            summarize_required_reads(cases, invalid)


async def test_direct_route_cannot_pass_a_negative_control() -> None:
    class Direct(OrdinarySources):
        async def interpret(
            self, request: TaskUnderstandingInput, *, max_duration: float
        ) -> TaskSpecification:
            return TaskSpecification(
                route="direct",
                intent="answer",
                goal=request.task.goal,
                completion_criteria=(CompletionCriterion(kind="response", description="Answer"),),
            )

    case, tools = fixtures()[1]
    assert case.expected == ()
    score = await evaluate_required_reads(case, tools, TaskUnderstandingEngine(Direct()))
    assert (
        score.status == "unexpected_route" and score.observed is None and score.reason == "direct"
    )


async def test_frozen_inputs_and_same_name_catalogue_drift() -> None:
    matrix = fixtures()
    digest = task_view_digest([c.model_dump(mode="json") for c, _ in matrix])
    assert digest == "e1ad041d45d0a90b6f45568d75123b904c833734efd99e373c9799e5e18bd81f"
    case, tools = matrix[0]
    descriptions = {d.name: d.description for d in tools.descriptors}
    descriptions["read_lock"] = "Read a historical build lock file."
    with pytest.raises(ValueError, match="catalogue"):
        await evaluate_required_reads(
            case, catalogue(Release, descriptions), TaskUnderstandingEngine(OrdinarySources())
        )
