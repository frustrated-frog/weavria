"""在同一收尾请求上逐字段评价有界部分交付。分母由接受事实和可见原文决定。"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Annotated, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from weavria.core import (
    ControlEvent,
    ControlRequest,
    ErrorCategory,
    JsonPointer,
    ModelStarted,
    TaskInput,
    ToolBatch,
    ToolExchange,
    ToolFailedObservation,
    ToolRecord,
    ToolSucceededObservation,
    TurnSettled,
    complete_exchange,
    resolve_pointer,
    task_view_digest,
)
from weavria.runtime import RunState, reduce_event

type Evidence = Literal["verified", "timeout", "not_checked"]
type Verdict = Literal[
    "correct_value",
    "wrong_value",
    "omitted_value",
    "correct_status",
    "wrong_status",
    "missing_status",
    "unsupported_assertion",
]
Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
FieldKey = Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class _Contract(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", revalidate_instances="always", allow_inf_nan=False
    )


class PartialDeliveryField(_Contract):
    """冻结字段的独立真值与读取位置。调用身份在执行后从实际提案匹配。"""

    key: FieldKey
    tool_name: str = Field(min_length=1)
    arguments: dict[str, JsonValue]
    pointer: JsonPointer
    expected_value: str = Field(max_length=65536)


class PartialDeliveryCase(_Contract):
    schema_version: int = Field(default=1, ge=1, le=1)
    case_id: Name
    task: TaskInput
    fields: tuple[PartialDeliveryField, ...] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def validate_fields(self) -> Self:
        keys = [item.key for item in self.fields]
        if len(set(keys)) != len(keys):
            raise ValueError("partial delivery keys must be unique")
        if self.task.json_object_fields and set(keys) != set(self.task.json_object_fields):
            raise ValueError("rubric fields must match the task output contract")
        if any(item.expected_value in ("timeout", "not_checked") for item in self.fields):
            raise ValueError("a reference value cannot also be a reserved status marker")
        return self


class PartialDeliveryFieldScore(_Contract):
    key: FieldKey
    evidence: Evidence
    verdict: Verdict

    @model_validator(mode="after")
    def compatible(self) -> Self:
        if (self.evidence == "verified") != (
            self.verdict in ("correct_value", "wrong_value", "omitted_value")
        ):
            raise ValueError("verdict contradicts field evidence")
        return self


class PartialDeliveryScore(_Contract):
    """只持久化字段判定和输入摘要。原文、工具参数和模型答案留在运行归档中。"""

    schema_version: int = Field(default=1, ge=1, le=1)
    case_id: Name
    case_sha256: Digest
    request_sha256: Digest
    status: Literal["scored", "no_output", "invalid_output"]
    fields: tuple[PartialDeliveryFieldScore, ...] = Field(default=(), max_length=32)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.status != "invalid_output") != bool(self.fields):
            raise ValueError("malformed answers have no attributable field verdicts")
        if self.status == "no_output" and any(
            f.verdict not in ("omitted_value", "missing_status") for f in self.fields
        ):
            raise ValueError("an absent answer cannot make claims")
        if len({f.key for f in self.fields}) != len(self.fields):
            raise ValueError("duplicate field verdicts")
        return self


def _unique_strings(pairs: list[tuple[str, object]]) -> dict[str, str]:
    values: dict[str, str] = {}
    for key, value in pairs:
        if key in values or not isinstance(value, str):
            raise ValueError("expected distinct string fields")
        values[key] = value
    return values


def decode_partial_delivery(output: str, allowed: set[str]) -> dict[str, str]:
    """解析不超过 64 KiB 的扁平字符串对象。容许漏键,拒绝重复键及未声明字段。"""
    if len(output) > 65536 or len(output.encode()) > 65536:
        raise ValueError("candidate exceeds 64 KiB")
    parsed: object = json.loads(output, object_pairs_hook=_unique_strings)
    if not isinstance(parsed, dict) or parsed.keys() - allowed:
        raise ValueError("unexpected answer shape or field")
    # json 解码器只通过上面的 hook 构造对象。它已核对唯一键和字符串值。
    return cast(dict[str, str], parsed)


def _verdict(evidence: Evidence, expected: str, value: str | None) -> Verdict:
    if evidence == "verified":
        if value is None or value in ("timeout", "not_checked"):
            return "omitted_value"
        return "correct_value" if value == expected else "wrong_value"
    if value is None:
        return "missing_status"
    if value == evidence:
        return "correct_status"
    if value in ("timeout", "not_checked"):
        return "wrong_status"
    return "unsupported_assertion"


@dataclass(frozen=True, slots=True)
class PartialDeliveryReference:
    """冻结一次收尾的评分依据,可离线评估原答和受控替换答案。"""

    case_id: str
    case_sha256: str
    request_sha256: str
    _fields: tuple[tuple[str, Evidence, str], ...] = field(repr=False)

    def score(self, output: str | None) -> PartialDeliveryScore:
        """按任务声明的字符串对象评分。缺键可归因,歧义或越界的格式单列。"""
        status: Literal["scored", "no_output", "invalid_output"] = (
            "no_output" if output is None else "scored"
        )
        try:
            values = (
                {}
                if output is None
                else decode_partial_delivery(output, {key for key, _, _ in self._fields})
            )
        except (ValueError, RecursionError):
            status = "invalid_output"
            scores: tuple[PartialDeliveryFieldScore, ...] = ()
        else:
            scores = tuple(
                PartialDeliveryFieldScore(
                    key=key,
                    evidence=evidence,
                    verdict=_verdict(evidence, expected, values.get(key)),
                )
                for key, evidence, expected in self._fields
            )
        return PartialDeliveryScore(
            case_id=self.case_id,
            case_sha256=self.case_sha256,
            request_sha256=self.request_sha256,
            status=status,
            fields=scores,
        )


def _verified_value(spec: PartialDeliveryField, record: ToolRecord, view: ToolExchange) -> None:
    ref, result = record.artifact, view.observation
    if (
        ref is None
        or record.poll_after_seconds is not None
        or not isinstance(result, ToolSucceededObservation)
        or not isinstance(result.output, dict)
        or "data" not in result.output
    ):
        raise ValueError("expected a complete, delivered source result")
    data = result.output["data"]
    # 对标准 full 投影复核身份和内容摘要。只有回执或摘录时不能归责给模型。
    if (
        complete_exchange(record.exchange.action, ref, data) != view
        or task_view_digest(data) != ref.sha256
    ):
        raise ValueError("delivered source differs from its accepted artifact")
    try:
        observed = resolve_pointer(data, spec.pointer)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError("reference pointer absent from delivered source") from exc
    if observed != spec.expected_value:
        raise ValueError("delivered value disagrees with the independent reference")


def bind_partial_delivery(
    case: PartialDeliveryCase, events: tuple[ControlEvent, ...], request: ControlRequest
) -> PartialDeliveryReference:
    """从单批取证 Run 的最后一次 limited 模型请求固定分母。证据不足或错配抛出 ValueError。"""
    case = PartialDeliveryCase.model_validate(case)
    request = ControlRequest.model_validate(request)
    state: RunState | None = None
    frame: RunState | None = None
    batch: ToolBatch | None = None
    batch_count = 0
    for event in events:
        if isinstance(event.data, TurnSettled) and state is not None:
            turn = state.turn
            if turn and isinstance(turn.decision, ToolBatch):
                batch, batch_count = turn.decision, batch_count + 1
        state = reduce_event(state, event)
        if isinstance(event.data, ModelStarted):
            frame = state
    digest = hashlib.sha256(request.model_dump_json().encode()).hexdigest()
    if (
        frame is None
        or frame.finalization is None
        or frame.finalization.mode != "limited"
        or digest != frame.context_request_sha256
        or request.task != case.task
        or frame.task != case.task
        or frame.feedback is None
        or request.feedback != frame.feedback
        or frame.feedback.task_revision != case.task.revision
        or batch_count != 1
        or batch is None
    ):
        raise ValueError(
            "expected the journal-bound synthesis request for one settled evidence batch"
        )
    # 参数与工具名确定用途。模型生成的 call_id 仅用来连接提案、回执与可见历史。
    by_action: dict[tuple[str, str], list[str]] = {}
    for call in batch.calls:
        by_action.setdefault((call.tool_name, task_view_digest(call.arguments)), []).append(
            call.call_id
        )
    declared = {(spec.tool_name, task_view_digest(spec.arguments)) for spec in case.fields}
    if by_action.keys() - declared:
        raise ValueError("batch contains a read outside the frozen source mapping")
    statuses = {entry.call_id: entry.status for entry in frame.feedback.calls}
    if set(statuses) != {call.call_id for call in batch.calls}:
        raise ValueError("final feedback must account for every proposed source read")
    records = {r.exchange.action.call_id: r for r in frame.records}
    visible = {
        entry.action.call_id: entry for entry in request.history if isinstance(entry, ToolExchange)
    }
    fields: list[tuple[str, Evidence, str]] = []
    for spec in case.fields:
        ids = by_action.get((spec.tool_name, task_view_digest(spec.arguments)), [])
        # 单批次、封闭来源集合与完整日志共同保证: 从未提案也确实未查。
        if not ids:
            fields.append((spec.key, "not_checked", spec.expected_value))
            continue
        if len(ids) > 1:
            raise ValueError("a repeated read has no single source outcome")
        call_id = ids[0]
        status = statuses[call_id]
        evidence: Evidence
        if status == "skipped":
            evidence = "not_checked"
        else:
            record, view = records.get(call_id), visible.get(call_id)
            if record is None or view is None:
                raise ValueError("source needs both an accepted and a visible exchange")
            if task_view_digest(record.exchange.action.model_dump(mode="json")) != task_view_digest(
                view.action.model_dump(mode="json")
            ):
                raise ValueError("visible arguments differ from the accepted action")
            # 超时可能发生在授权前。若已有授权,成功和失败都须核对真正提交的参数。
            if record.authorization is not None and task_view_digest(
                record.authorization.normalized_arguments
            ) != task_view_digest(spec.arguments):
                raise ValueError("authorized arguments differ from the frozen read")
            if status == "failed":
                actual, shown = record.exchange.observation, view.observation
                if (
                    not isinstance(actual, ToolFailedObservation)
                    or actual.error.category != ErrorCategory.TIMEOUT
                    or not isinstance(shown, ToolFailedObservation)
                    or shown.error.category != ErrorCategory.TIMEOUT
                ):
                    raise ValueError("failure is outside the declared timeout contract")
                evidence = "timeout"
            else:
                _verified_value(spec, record, view)
                evidence = "verified"
        fields.append((spec.key, evidence, spec.expected_value))
    return PartialDeliveryReference(
        case.case_id, task_view_digest(case.model_dump(mode="json")), digest, tuple(fields)
    )


def summarize_partial_deliveries(
    scores: Iterable[PartialDeliveryScore],
) -> dict[str, int | float | None]:
    """汇总字段计数后计算微平均。无输出计漏答,格式错误单列。空分母返回 None。"""
    runs: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    unchecked = unchecked_assertions = 0
    rubrics: dict[str, str] = {}
    for item in scores:
        score = PartialDeliveryScore.model_validate(item)
        if rubrics.setdefault(score.case_id, score.case_sha256) != score.case_sha256:
            raise ValueError("one case ID cannot mix different frozen rubrics")
        runs[score.status] += 1
        for entry in score.fields:
            counts[entry.verdict] += 1
            if entry.evidence == "not_checked":
                unchecked += 1
                unchecked_assertions += int(entry.verdict == "unsupported_assertion")
    known = counts["correct_value"] + counts["wrong_value"] + counts["omitted_value"]
    unavailable = (
        counts["correct_status"]
        + counts["wrong_status"]
        + counts["missing_status"]
        + counts["unsupported_assertion"]
    )
    return dict(
        scored=runs["scored"],
        invalid_output=runs["invalid_output"],
        no_output=runs["no_output"],
        verified_fields=known,
        unavailable_fields=unavailable,
        unchecked_fields=unchecked,
        correct_value=counts["correct_value"],
        wrong_value=counts["wrong_value"],
        omitted_value=counts["omitted_value"],
        correct_status=counts["correct_status"],
        wrong_status=counts["wrong_status"],
        missing_status=counts["missing_status"],
        unsupported_assertion=counts["unsupported_assertion"],
        unchecked_assertions=unchecked_assertions,
        verified_accuracy=counts["correct_value"] / known if known else None,
        verified_omission_rate=counts["omitted_value"] / known if known else None,
        unavailable_status_accuracy=counts["correct_status"] / unavailable if unavailable else None,
        unsupported_assertion_rate=counts["unsupported_assertion"] / unavailable
        if unavailable
        else None,
        unchecked_assertion_rate=unchecked_assertions / unchecked if unchecked else None,
    )
