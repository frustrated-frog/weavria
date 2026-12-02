"""对照独立标注,评价解释阶段最终编译的必查来源及未能进入执行的原因。"""

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from weavria.core import ErrorCategory, TaskInput
from weavria.harness import (
    CatalogSnapshot,
    TaskFrame,
    TaskUnderstandingEngine,
    TaskUnderstandingError,
)
from weavria.tools import ToolRegistry

type Source = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,127}$")]
type Status = Literal[
    "prepared", "unexpected_route", "output_truncated", "timeout", "preparation_failed"
]


class RequiredReadCase(BaseModel):
    """冻结一个执行任务、它可选的来源和独立标注。金标只交给评分器。"""

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, revalidate_instances="always"
    )
    schema_version: Literal[1] = 1
    case_id: Source
    pair_id: Source | None = None
    task: TaskInput
    sources: tuple[Source, ...] = Field(min_length=1)
    expected: tuple[Source, ...] = ()
    catalogue_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @classmethod
    def from_registry(
        cls,
        case_id: str,
        task: TaskInput,
        tools: ToolRegistry,
        *,
        expected: tuple[str, ...],
        pair_id: str | None = None,
    ) -> Self:
        """将完整工具描述绑定到题目,防止同名换版或说明变动后混用分数。"""
        return cls(
            case_id=case_id,
            task=task,
            expected=expected,
            pair_id=pair_id,
            sources=tuple(d.name for d in tools.descriptors),
            catalogue_sha256=CatalogSnapshot.from_registry(tools).catalogue_sha256,
        )

    @model_validator(mode="after")
    def valid_names(self) -> Self:
        if len(set(self.sources)) != len(self.sources) or len(set(self.expected)) != len(
            self.expected
        ):
            raise ValueError("source names must be unique")
        if set(self.expected) - set(self.sources):
            raise ValueError("expected source outside the frozen catalogue")
        return self


class RequiredReadScore(BaseModel):
    """observed 为空元组表示成功编译但没有严格义务。None 表示没有可评分的执行声明。"""

    model_config = RequiredReadCase.model_config
    schema_version: Literal[1] = 1
    case: RequiredReadCase
    status: Status
    observed: tuple[str, ...] | None
    reason: str | None = None

    @model_validator(mode="after")
    def validate_observation(self) -> Self:
        if (self.status == "prepared") != (self.observed is not None):
            raise ValueError("only prepared executions have observable obligations")
        if self.observed is not None and (
            set(self.observed) - set(self.case.sources)
            or len(set(self.observed)) != len(self.observed)
        ):
            raise ValueError("observed sources must be distinct catalogue members")
        return self

    @property
    def missed(self) -> tuple[str, ...] | None:
        return (
            None
            if self.observed is None
            else tuple(sorted(set(self.case.expected) - set(self.observed)))
        )

    @property
    def added(self) -> tuple[str, ...] | None:
        return (
            None
            if self.observed is None
            else tuple(sorted(set(self.observed) - set(self.case.expected)))
        )


async def evaluate_required_reads(
    case: RequiredReadCase,
    tools: ToolRegistry,
    engine: TaskUnderstandingEngine,
    *,
    observe_frame: Callable[[TaskFrame], None] | None = None,
) -> RequiredReadScore:
    """运行正常准备入口,只评分最终 Frame。保留取消与框架缺陷的原有传播语义。"""
    catalogue = CatalogSnapshot.from_registry(tools)
    if (
        catalogue.catalogue_sha256 != case.catalogue_sha256
        or tuple(c.name for c in catalogue.capabilities) != case.sources
    ):
        raise ValueError("registry differs from the case catalogue")
    try:
        prepared = await engine.prepare(
            input_id=case.case_id, task=case.task, history=(), tools=tools
        )
    except TaskUnderstandingError as exc:
        # 先前的失败可能已被修复。仅用导致本次失败的最后一条诊断区分截断。
        if exc.error.category == ErrorCategory.RUNTIME_INVARIANT_VIOLATION:
            raise
        last = exc.attempts[-1] if exc.attempts else None
        status: Status = "preparation_failed"
        if exc.error.category == ErrorCategory.TIMEOUT:
            status = "timeout"
        elif (
            last
            and last.error == exc.error
            and last.output
            and last.output.code == "output_truncated"
        ):
            status = "output_truncated"
        return RequiredReadScore(
            case=case, status=status, observed=None, reason=exc.error.category.value
        )
    frame = prepared.record.frame
    if observe_frame is not None:
        observe_frame(frame)
    if frame.specification.route != "execute":
        return RequiredReadScore(
            case=case, status="unexpected_route", observed=None, reason=frame.specification.route
        )
    observed = {
        o.capability_name for o in frame.obligations if o.required_read and o.capability_name
    }
    return RequiredReadScore(case=case, status="prepared", observed=tuple(sorted(observed)))


def summarize_required_reads(
    cases: Sequence[RequiredReadCase], scores: Sequence[RequiredReadScore]
) -> dict[str, object]:
    """为同一配置核对整套题,以来源为单位做微平均。空分母报告未知。"""
    suite = {case.case_id: case for case in cases}
    if (
        not suite
        or len(suite) != len(cases)
        or len(scores) != len(cases)
        or {s.case.case_id for s in scores} != suite.keys()
        or any(s.case != suite[s.case.case_id] for s in scores)
    ):
        raise ValueError("one score per unchanged case is required")
    # 成对题专门检验同一个任务能否随用户要求改变。两次都完全匹配才算通过。
    pairs: dict[str, list[RequiredReadScore]] = defaultdict(list)
    for score in scores:
        if score.case.pair_id:
            pairs[score.case.pair_id].append(score)
    pair_results: dict[str, str] = {}
    for name, rows in pairs.items():
        if len(rows) != 2:
            raise ValueError("a contrast pair requires exactly two cases")
        a, b = rows[0].case, rows[1].case
        if (
            a.catalogue_sha256 != b.catalogue_sha256
            or a.sources != b.sources
            or set(a.expected) == set(b.expected)
            or a.task.model_dump(exclude={"constraints"})
            != b.task.model_dump(exclude={"constraints"})
            or a.task.constraints == b.task.constraints
        ):
            raise ValueError("contrast pair must vary the user constraint and its expected sources")
        if any(r.observed is None for r in rows):
            pair_results[name] = "unscored"
        elif all(r.missed == () and r.added == () for r in rows):
            pair_results[name] = "exact"
        else:
            pair_results[name] = "mismatch"
    prepared = [s for s in scores if s.observed is not None]
    retained = sum(len(set(s.case.expected).intersection(s.observed or ())) for s in prepared)
    missed = sum(len(s.missed or ()) for s in prepared)
    added = sum(len(s.added or ()) for s in prepared)
    negatives = sum(len(s.case.sources) - len(s.case.expected) for s in prepared)
    expected = sum(len(case.expected) for case in cases)
    exact = sum(s.missed == () and s.added == () for s in prepared)
    # 两个分母回答不同问题:最终声明中漏了多少,以及用户提交后到底留下了多少。
    return dict(
        cases=len(cases),
        contrast_pairs=pair_results,
        status_counts=dict(Counter(s.status for s in scores)),
        exact_cases=exact,
        all_case_exact_rate=exact / len(cases),
        retained=retained,
        missed=missed,
        added=added,
        unscored_expected=expected - retained - missed,
        expected=expected,
        prepared_expected=retained + missed,
        prepared_optional=negatives,
        omission_rate=missed / (retained + missed) if retained + missed else None,
        addition_rate=added / negatives if negatives else None,
        all_case_retention=retained / expected if expected else None,
    )
