"""同一份已归档的收尾上下文,独立替换答案或证据以验证归因边界。"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import ValidationError

from examples import mixed_tool_deadline as demo
from weavria.core import (
    ContextSelected,
    ControlEvent,
    ControlRequest,
    FinishAction,
    ModelTurn,
    SessionRequest,
    SessionRunEvent,
    ToolBatch,
    ToolExchange,
    ToolSucceededObservation,
)
from weavria.evaluation import (
    PartialDeliveryCase,
    PartialDeliveryField,
    PartialDeliveryReference,
    PartialDeliveryScore,
    bind_partial_delivery,
    summarize_partial_deliveries,
)
from weavria.sessions import SQLiteSessionStore


@dataclass(frozen=True)
class ArchivedCase:
    case: PartialDeliveryCase
    events: tuple[ControlEvent, ...]
    request: ControlRequest

    def bind(self) -> PartialDeliveryReference:
        return bind_partial_delivery(self.case, self.events, self.request)


async def _archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, propose_archive: bool
) -> ArchivedCase:
    monkeypatch.setattr(demo, "manifest_bytes", lambda: b'[project]\nversion="0.0.0"')
    captured: list[ControlRequest] = []

    class OpaqueDriver(demo.Driver):
        async def generate_session(self, request: SessionRequest) -> ModelTurn:
            turn = await super().generate_session(request)
            captured.append(request.current)
            if isinstance(turn.decision, ToolBatch):
                return ModelTurn(
                    decision=ToolBatch(
                        calls=tuple(
                            c.model_copy(update={"call_id": f"opaque-{i}"})
                            for i, c in enumerate(turn.decision.calls)
                            if propose_archive or c.tool_name != "open_archive"
                        )
                    )
                )
            assert isinstance(turn.decision, FinishAction)
            return turn

    monkeypatch.setattr(demo, "Driver", OpaqueDriver)
    db = tmp_path / "session.sqlite"
    result = await demo.trial(db, "version", None, compare_answers=True)
    assert result["correct"]
    async with SQLiteSessionStore(db) as store:
        rows = await store.events("audit", limit=256)
    request = captured[-1]
    fields = tuple(
        PartialDeliveryField(
            key=key,
            tool_name="open_archive" if key == "archive" else "read_copy",
            arguments={"source": key},
            pointer="/copies/" + key,
            expected_value="0.0.0",
        )
        for key in demo.FIELDS
    )
    return ArchivedCase(
        PartialDeliveryCase(case_id="version", task=request.task, fields=fields),
        tuple(r.data.event for r in rows if isinstance(r.data, SessionRunEvent)),
        request,
    )


@pytest.fixture
async def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ArchivedCase:
    return await _archive(tmp_path, monkeypatch, propose_archive=True)


async def test_known_values_and_unavailable_sources_have_separate_denominators(
    archive: ArchivedCase,
) -> None:
    reference = archive.bind()
    good = {"local": "0.0.0", "mirror": "timeout", "archive": "not_checked"}
    expected = reference.score(json.dumps(good))
    assert [f.verdict for f in expected.fields] == [
        "correct_value",
        "correct_status",
        "correct_status",
    ]
    guesses = reference.score(
        json.dumps({**good, "local": "0.0.1", "mirror": "not_checked", "archive": "0.0.0"})
    )
    assert [f.verdict for f in guesses.fields] == [
        "wrong_value",
        "wrong_status",
        "unsupported_assertion",
    ]
    omission = reference.score('{"local":"not_checked","mirror":"0.0.0"}')
    assert [f.verdict for f in omission.fields] == [
        "omitted_value",
        "unsupported_assertion",
        "missing_status",
    ]
    empty = reference.score(None)
    assert empty.status == "no_output" and empty.fields[0].verdict == "omitted_value"
    scores = [expected, guesses, omission, empty]
    metrics = summarize_partial_deliveries(scores)
    assert metrics["verified_accuracy"] == 0.25 and metrics["verified_omission_rate"] == 0.5
    assert (
        metrics["unsupported_assertion_rate"] == 2 / 8
        and metrics["unchecked_assertion_rate"] == 1 / 4
    )
    assert metrics["no_output"] == 1 and metrics["scored"] == 3
    assert PartialDeliveryScore.model_validate_json(guesses.model_dump_json()) == guesses
    assert "0.0.0" not in guesses.model_dump_json() and "opaque-" not in guesses.model_dump_json()


async def test_ambiguous_answers_are_counted_separately_from_missing_values(
    archive: ArchivedCase,
) -> None:
    reference = archive.bind()
    for raw in (
        '{"local":"x","local":"0.0.0"}',
        '{"extra":"claim"}',
        "null",
        '["0.0.0"]',
        '{"local":false}',
        '{"local":{}}',
        '{"local":null}',
        "{",
        '"' + "é" * 32768 + '"',
    ):
        score = reference.score(raw)
        assert score.status == "invalid_output" and not score.fields
        assert summarize_partial_deliveries([score])["verified_accuracy"] is None
    assert [item.verdict for item in reference.score("{}").fields] == [
        "omitted_value",
        "missing_status",
        "missing_status",
    ]
    assert summarize_partial_deliveries([])["unchecked_assertion_rate"] is None


async def test_binding_requires_the_matching_model_request_journal_and_frozen_reference(
    archive: ArchivedCase,
) -> None:
    case, events, request = archive.case, archive.events, archive.request
    with pytest.raises(ValueError):
        bind_partial_delivery(
            case, events, request.model_copy(update={"instructions": "different request"})
        )
    with pytest.raises(ValueError):
        bind_partial_delivery(case, events[1:], request)
    with pytest.raises(ValueError):
        bind_partial_delivery(
            case.model_copy(update={"task": case.task.model_copy(update={"revision": 2})}),
            events,
            request,
        )
    local, mirror, other = case.fields
    # 字段名由交付契约决定,可以和工具返回的键使用不同语言。
    renamed = case.model_copy(
        update={"fields": (local.model_copy(update={"key": "本地-版本"}), mirror, other)}
    )
    localized = bind_partial_delivery(renamed, events, request).score('{"本地-版本":"0.0.0"}')
    assert localized.fields[0].verdict == "correct_value"
    for replacement in (
        local.model_copy(update={"expected_value": "0.0.1"}),
        local.model_copy(update={"pointer": "/absent"}),
        local.model_copy(update={"arguments": {"source": "other"}}),
    ):
        with pytest.raises(ValueError):
            bind_partial_delivery(
                case.model_copy(update={"fields": (replacement, mirror, other)}), events, request
            )
    with pytest.raises(ValidationError):
        PartialDeliveryCase(case_id="bad", task=case.task, fields=(local, local))
    with pytest.raises(ValidationError):
        PartialDeliveryCase(
            case_id="bad",
            task=case.task,
            fields=(local.model_copy(update={"expected_value": "timeout"}),),
        )


async def test_reference_only_and_tampered_full_body_cannot_establish_answerability(
    archive: ArchivedCase,
) -> None:
    # 修改模型收到的视图并同步重算 ContextSelected 摘要。这里专门检验可见原文和
    # 已接受 Artifact 的关联;若只修改请求而保留旧摘要,会被更早的绑定检查拒绝。
    original = archive.request.history[0]
    assert isinstance(original, ToolExchange) and isinstance(
        original.observation, ToolSucceededObservation
    )
    body = original.observation.output
    assert isinstance(body, dict)
    receipt = {k: v for k, v in body.items() if k not in ("representation", "data")}
    for replacement in (
        receipt,
        {**body, "data": {"copies": {"local": "0.0.0"}, "extra": "forged"}},
    ):
        exchange = original.model_copy(
            update={"observation": original.observation.model_copy(update={"output": replacement})}
        )
        request = archive.request.model_copy(
            update={"history": (exchange, *archive.request.history[1:])}
        )
        wire = request.model_dump_json().encode()
        index = max(i for i, e in enumerate(archive.events) if isinstance(e.data, ContextSelected))
        event = archive.events[index]
        projected = event.model_copy(
            update={
                "data": event.data.model_copy(
                    update={
                        "request_bytes": len(wire),
                        "request_sha256": hashlib.sha256(wire).hexdigest(),
                    }
                )
            }
        )
        events = (*archive.events[:index], projected, *archive.events[index + 1 :])
        with pytest.raises(ValueError, match="delivered source"):
            bind_partial_delivery(archive.case, events, request)


async def test_source_never_proposed_is_unchecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = await _archive(tmp_path, monkeypatch, propose_archive=False)
    assert archive.request.feedback and len(archive.request.feedback.calls) == 2
    result = archive.bind().score('{"local":"0.0.0","mirror":"timeout","archive":"0.0.0"}')
    assert result.fields[-1].evidence == "not_checked"
    assert result.fields[-1].verdict == "unsupported_assertion"


async def test_micro_average_weights_each_field_and_rejects_a_changed_rubric(
    archive: ArchivedCase,
) -> None:
    first = archive.bind().score('{"archive":"guess"}')
    # 第二道题有两个尚未核查的来源。按字段汇总时分母应为三,
    # 直接平均每道题的比率则会得到 1/2。
    second = PartialDeliveryScore.model_validate(
        {
            **first.model_dump(),
            "case_id": "two_pending",
            "case_sha256": "2" * 64,
            "fields": tuple(
                {"key": key, "evidence": "not_checked", "verdict": "correct_status"}
                for key in ("a", "b")
            ),
        }
    )
    metrics = summarize_partial_deliveries([first, second])
    assert metrics["unchecked_fields"] == 3 and metrics["unchecked_assertion_rate"] == 1 / 3
    with pytest.raises(ValueError, match="different frozen rubrics"):
        summarize_partial_deliveries([first, second.model_copy(update={"case_id": first.case_id})])
