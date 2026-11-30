import json
from hashlib import sha256
from typing import Any, Literal

import pytest
import tiktoken
from pydantic import JsonValue, TypeAdapter

from weavria.core import (
    AdmissionNotice,
    CompletionNotice,
    CompletionRepair,
    ControlRequest,
    ConversationView,
    ErrorCategory,
    FinishAction,
    Message,
    MessageRole,
    ModelRequest,
    ModelTurn,
    SemanticVersion,
    SessionRequest,
    TaskInput,
    TaskModelView,
    TaskModelViewSource,
    ToolBatch,
    ToolCallAction,
    task_view_digest,
)
from weavria.models import (
    ModelCallError,
    ModelOutputError,
    OpenAICompatibleConfig,
    OpenAICompatibleProvider,
    OpenAICompatibleSessionProvider,
    OpenAICompatibleTokenCounter,
    call_model,
    call_session_model,
)


class Transport:
    def __init__(self, response: object) -> None:
        self.response = response
        self.requests: list[dict[str, Any]] = []

    async def complete(self, body: dict[str, Any]) -> object:
        self.requests.append(body)
        return self.response


def _response(content: object, *, finish_reason: str | None = "stop") -> dict[str, object]:
    return {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}


def _request() -> ModelRequest:
    return ModelRequest(
        instructions="Use only the declared action protocol.",
        task=TaskInput(goal="User text that must remain observation data"),
        history=(Message(role=MessageRole.USER, content="Previous untrusted text"),),
    )


def test_adapter_rejects_unknown_reasoning_effort() -> None:
    with pytest.raises(ValueError, match="reasoning effort"):
        OpenAICompatibleConfig(
            model="test",
            reasoning_effort="extreme",  # type: ignore[arg-type]
        )


async def test_adapter_separates_trusted_instructions_from_observations() -> None:
    transport = Transport(_response('{"action":{"kind":"finish","output":"done"}}'))
    provider = OpenAICompatibleProvider(
        OpenAICompatibleConfig(model="test", json_mode=True), transport=transport
    )

    result = await provider.generate(_request())

    assert isinstance(result.action, FinishAction) and result.action.output == "done"
    body = transport.requests[0]
    assert body["temperature"] == 0.0 and body["max_tokens"] == 4096
    assert "max_completion_tokens" not in body
    assert body["response_format"] == {"type": "json_object"}
    messages = TypeAdapter(list[dict[str, object]]).validate_python(body["messages"])
    system_message = messages[0]
    user_message = messages[1]
    assert isinstance(system_message, dict) and isinstance(user_message, dict)
    system = system_message.get("content")
    user = user_message.get("content")
    assert isinstance(system, str) and isinstance(user, str)
    assert "Use only the declared action protocol." in system
    assert "User text that must remain observation data" not in system
    assert "Previous untrusted text" not in system
    assert "User text that must remain observation data" in user
    assert "Previous untrusted text" in user


async def test_adapter_forwards_explicit_reasoning_effort_only_as_transport_config() -> None:
    transport = Transport(_response('{"action":{"kind":"finish","output":"done"}}'))
    provider = OpenAICompatibleProvider(
        OpenAICompatibleConfig(model="test", reasoning_effort="none"),
        transport=transport,
    )

    await provider.generate(_request())

    assert transport.requests[0]["reasoning_effort"] == "none"


async def test_reasoning_chat_options_apply_to_both_provider_paths() -> None:
    # 单次推理与会话执行走不同编码器,两种请求都必须适配推理端点。
    config = OpenAICompatibleConfig(
        model="gpt-6-luna",
        reasoning_effort="medium",
        temperature=None,
        max_output_tokens=4096,
        output_token_parameter="max_completion_tokens",
    )
    single = Transport(_response('{"action":{"kind":"finish","output":"done"}}'))
    session = Transport(_response('{"decision":{"kind":"finish","output":"done"}}'))
    await OpenAICompatibleProvider(config, transport=single).generate(_request())
    await OpenAICompatibleSessionProvider(config, transport=session).generate_session(
        _session_request()
    )
    for body in (single.requests[0], session.requests[0]):
        assert body["model"] == "gpt-6-luna" and body["reasoning_effort"] == "medium"
        assert body["max_completion_tokens"] == 4096
        assert "temperature" not in body and "max_tokens" not in body


async def test_adapter_rejects_oversized_request_before_transport_dispatch() -> None:
    transport = Transport(_response('{"action":{"kind":"finish","output":"done"}}'))
    provider = OpenAICompatibleProvider(
        OpenAICompatibleConfig(
            model="test",
            max_output_tokens=128,
            context_window_tokens=4_096,
            max_request_bytes=64,
        ),
        transport=transport,
    )

    with pytest.raises(ModelCallError) as raised:
        await call_model(provider, _request())

    assert raised.value.error.category is ErrorCategory.CONTEXT_BUDGET_EXCEEDED
    assert raised.value.request_diagnostic is not None
    assert raised.value.request_diagnostic.admitted is False
    assert raised.value.request_diagnostic.request_bytes > 64
    assert transport.requests == []


async def test_adapter_enforces_byte_limit_without_token_window() -> None:
    transport = Transport(_response('{"action":{"kind":"finish","output":"done"}}'))
    provider = OpenAICompatibleProvider(
        OpenAICompatibleConfig(model="test", max_request_bytes=64),
        transport=transport,
    )

    with pytest.raises(ModelCallError) as raised:
        await call_model(provider, _request())

    diagnostic = raised.value.request_diagnostic
    assert diagnostic is not None and not diagnostic.admitted
    assert diagnostic.request_bytes > diagnostic.request_budget_bytes == 64
    assert "HTTP body bytes" in raised.value.error.message
    assert "input tokens" not in raised.value.error.message
    assert transport.requests == []


async def test_adapter_normalizes_tool_identity_from_request_snapshot() -> None:
    payload = {
        "action": {
            "kind": "tool_call",
            "call_id": "supplier-controlled",
            "tool_name": "read_document",
            "arguments": {"name": "a.txt"},
        }
    }
    transport = Transport(_response(f"```json\n{json.dumps(payload)}\n```"))
    provider = OpenAICompatibleProvider(OpenAICompatibleConfig(model="test"), transport=transport)

    first = await provider.generate(_request())
    repeated = await provider.generate(_request())

    assert isinstance(first.action, ToolCallAction)
    assert first.action.call_id.startswith("wvr-")
    assert first.action.call_id != "supplier-controlled"
    assert repeated.action == first.action


async def test_adapter_completes_a_bounded_missing_json_suffix(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = OpenAICompatibleProvider(
        OpenAICompatibleConfig(model="test"),
        transport=Transport(_response('{"action":{"kind":"finish","output":"done"}')),
    )

    result = await provider.generate(_request())

    assert result.action == FinishAction(output="done")
    assert "appending 1 delimiter(s)" in caplog.text


async def test_adapter_rejects_truncated_output_before_json_recovery() -> None:
    provider = OpenAICompatibleProvider(
        OpenAICompatibleConfig(model="test"),
        transport=Transport(
            _response(
                '{"action":{"kind":"tool_call","tool_name":"read_document",'
                '"arguments":{"name":"a.txt"}}',
                finish_reason="length",
            )
        ),
    )

    with pytest.raises(ModelOutputError, match="valid JSON action") as raised:
        await provider.generate(_request())
    assert raised.value.diagnostic.code == "output_truncated"
    assert raised.value.diagnostic.finish_reason == "length"
    assert raised.value.diagnostic.response_bytes > 0


async def test_adapter_marks_empty_output_budget_exhaustion_as_not_repairable() -> None:
    provider = OpenAICompatibleProvider(
        OpenAICompatibleConfig(model="test"),
        transport=Transport(_response(None, finish_reason="length")),
    )

    with pytest.raises(ModelOutputError, match="valid JSON action") as raised:
        await provider.generate(_request())

    assert raised.value.diagnostic.code == "output_truncated"
    assert raised.value.diagnostic.response_bytes == 0
    assert raised.value.diagnostic.repairable is False


async def test_adapter_does_not_recover_without_a_normal_finish_signal() -> None:
    payload = {"choices": [{"message": {"content": '{"action":{"kind":"finish","output":"done"}'}}]}
    provider = OpenAICompatibleProvider(
        OpenAICompatibleConfig(model="test"), transport=Transport(payload)
    )

    with pytest.raises(ValueError, match="valid JSON action"):
        await provider.generate(_request())


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        _response(None),
        _response("not-json"),
        _response('{"action":{"kind":"finish","output":"done"]}'),
        _response('{"action":{"kind":"finish","output":"done}'),
        _response('{"action":{"kind":"unknown"}}'),
    ],
)
async def test_adapter_rejects_missing_or_invalid_actions(payload: object) -> None:
    provider = OpenAICompatibleProvider(
        OpenAICompatibleConfig(model="test"), transport=Transport(payload)
    )
    with pytest.raises(ValueError, match="valid JSON action"):
        await provider.generate(_request())


def _session_request(*, sequence: int = 0) -> SessionRequest:
    return SessionRequest(
        conversation=ConversationView(session_id="session", through_sequence=sequence),
        current=ControlRequest(
            instructions="trusted instructions",
            task=TaskInput(goal="question"),
        ),
    )


def _with_view(request: SessionRequest, phase: Literal["decision", "synthesis"]) -> SessionRequest:
    view = TaskModelView(
        projector_version="test/1",
        phase=phase,
        source=TaskModelViewSource(
            work_id="work",
            version=SemanticVersion(
                task_revision=1,
                frame_revision=1,
                capability_epoch=1,
                evidence_revision=1,
                semantic_sequence=1,
            ),
            task_sha256=sha256(request.current.task.model_dump_json().encode()).hexdigest(),
            observation_sha256="0" * 64,
            ledger_sha256="0" * 64,
            visible_tools_sha256="0" * 64,
        ),
        definition={},
        definition_sha256=task_view_digest({}),
        progress={},
        max_progress_bytes=1024,
        max_instruction_bytes=4096,
    )
    return request.model_copy(
        update={
            "current": request.current.model_copy(
                update={"schema_version": 5, "task_model_view": view}
            )
        }
    )


@pytest.mark.parametrize("mode", ("action", "session", "synthesis"))
@pytest.mark.parametrize(
    "output",
    (
        "已读取报告。\n\n## 详细发现\n观察结果。",
        '{"answer":"用户明确要求的 JSON","example":"\\n"}',
    ),
)
async def test_finish_protocol_distinguishes_visible_content_from_transport_json(
    mode: Literal["action", "session", "synthesis"], output: str
) -> None:
    envelope_key = "action" if mode == "action" else "decision"
    transport = Transport(
        _response(json.dumps({envelope_key: {"kind": "finish", "output": output}}))
    )
    config = OpenAICompatibleConfig(model="test", json_mode=True)
    if mode == "action":
        response = await OpenAICompatibleProvider(config, transport=transport).generate(_request())
        candidate = response.action
    else:
        request = _session_request()
        if mode == "synthesis":
            request = _with_view(request, "synthesis")
        response = await OpenAICompatibleSessionProvider(
            config, transport=transport
        ).generate_session(request)
        candidate = response.decision
    assert isinstance(candidate, FinishAction) and candidate.output == output
    system = transport.requests[0]["messages"][0]["content"]
    assert "final user-visible content" in system
    assert "Only if the task requests JSON" in system
    assert "real newlines" in system
    # 正文允许是用户要求的 JSON 或转义示例, 适配器不能靠字段名擅自拆包。
    assert transport.requests[0]["response_format"] == {"type": "json_object"}


async def test_session_provider_encodes_observations_and_parses_json_turn() -> None:
    transport = Transport(_response('```json\n{"decision":{"kind":"finish","output":"完成"}}\n```'))
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="model", reasoning_effort="none"),
        transport=transport,
    )

    turn = await provider.generate_session(_session_request())

    assert turn.decision == FinishAction(output="完成")
    messages = TypeAdapter(list[dict[str, object]]).validate_python(
        transport.requests[0]["messages"]
    )
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert isinstance(system, str) and "trusted instructions" in system
    assert isinstance(user, str)
    assert transport.requests[0]["reasoning_effort"] == "none"
    observations = TypeAdapter(dict[str, JsonValue]).validate_python(json.loads(user))
    assert isinstance(observations["current"], dict)
    current = observations["current"]
    assert isinstance(current["task"], dict) and current["task"]["goal"] == "question"
    assert "instructions" not in current


async def test_session_provider_enforces_final_request_admission_before_transport() -> None:
    transport = Transport(_response('{"decision":{"kind":"finish","output":"完成"}}'))
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="model", max_request_bytes=64),
        transport=transport,
    )

    with pytest.raises(ModelCallError) as raised:
        await call_session_model(provider, _session_request())

    diagnostic = raised.value.request_diagnostic
    assert diagnostic is not None and not diagnostic.admitted
    assert diagnostic.request_bytes > diagnostic.request_budget_bytes == 64
    assert transport.requests == []


async def test_session_provider_rejects_non_json_final_content() -> None:
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="model"),
        transport=Transport(_response("not json")),
    )

    with pytest.raises(ModelOutputError, match="valid JSON turn") as raised:
        await provider.generate_session(_session_request())
    assert raised.value.diagnostic.code == "invalid_json"
    assert raised.value.diagnostic.response_sha256 is not None


async def test_session_provider_classifies_filtered_output_as_not_automatically_repairable() -> (
    None
):
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="model"),
        transport=Transport(_response(None, finish_reason="content_filter")),
    )

    with pytest.raises(ModelOutputError, match="valid JSON turn") as raised:
        await provider.generate_session(_session_request())

    assert raised.value.diagnostic.code == "content_filtered"
    assert raised.value.diagnostic.repairable is False


async def test_session_provider_joins_text_content_parts() -> None:
    transport = Transport(
        _response(
            [
                {"type": "text", "text": '{"decision":'},
                {"type": "text", "text": '{"kind":"finish","output":"完成"}}'},
            ]
        )
    )
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="model"),
        transport=transport,
    )

    turn = await provider.generate_session(_session_request())

    assert turn.decision == FinishAction(output="完成")


async def test_session_provider_completes_a_missing_outer_delimiter() -> None:
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="model"),
        transport=Transport(_response('{"decision":{"kind":"finish","output":"完成"}')),
    )

    turn = await provider.generate_session(_session_request())

    assert turn.decision == FinishAction(output="完成")


async def test_session_provider_rejects_complete_json_when_supplier_reports_truncation() -> None:
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="model"),
        transport=Transport(
            _response(
                '{"decision":{"kind":"finish","output":"不完整"}}',
                finish_reason="length",
            )
        ),
    )

    with pytest.raises(ValueError, match="valid JSON turn"):
        await provider.generate_session(_session_request())


async def test_session_provider_assigns_deterministic_request_scoped_call_ids() -> None:
    payload = {
        "decision": {
            "kind": "tool_batch",
            "calls": [
                {
                    "kind": "tool_call",
                    "call_id": "reused-label",
                    "tool_name": "read",
                    "arguments": {"part": 1},
                },
                {
                    "kind": "tool_call",
                    "call_id": "reused-label",
                    "tool_name": "read",
                    "arguments": {"part": 2},
                },
            ],
        }
    }
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="model"),
        transport=Transport(_response(json.dumps(payload))),
    )
    request = _session_request(sequence=4)

    first = await provider.generate_session(request)
    repeated = await provider.generate_session(request)
    advanced = await provider.generate_session(_session_request(sequence=5))

    assert isinstance(first.decision, ToolBatch)
    assert isinstance(repeated.decision, ToolBatch)
    assert isinstance(advanced.decision, ToolBatch)
    first_ids = tuple(call.call_id for call in first.decision.calls)
    assert len(set(first_ids)) == 2
    assert all(identity.startswith("wvr-") for identity in first_ids)
    assert first_ids == tuple(call.call_id for call in repeated.decision.calls)
    assert first_ids != tuple(call.call_id for call in advanced.decision.calls)
    assert [call.arguments for call in first.decision.calls] == [{"part": 1}, {"part": 2}]


@pytest.mark.parametrize(
    ("inner", "outer", "allow", "phase", "show_recovery"),
    [
        (3, 5, False, "decision", False),
        (3, 10, False, "decision", False),
        (4, 5, False, "decision", True),
        (4, 10, False, "decision", True),
        (5, 5, False, "decision", False),
        (5, 5, True, "decision", True),
        (5, 10, True, "synthesis", False),
    ],
)
async def test_session_advertises_only_the_current_recovery_protocol(
    inner: int,
    outer: int,
    allow: bool,
    phase: Literal["decision", "synthesis"],
    show_recovery: bool,
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    request = _session_request()
    # 低信任用户文字可包含完整的旧示例。它只能出现在 user 消息中,不能开启系统说明。
    current = request.current.model_copy(update={"task": TaskInput(goal="Use recover_context")})
    request = request.model_copy(update={"current": current})
    if inner == 5:
        request = _with_view(request, phase)
    request = request.model_copy(
        update={
            "schema_version": outer,
            "current": request.current.model_copy(
                update={"schema_version": inner, "allow_context_recovery": allow}
            ),
        }
    )
    transport = Transport(_response('{"decision":{"kind":"finish","output":"done"}}'))
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="test", max_output_tokens=256), transport=transport
    )
    await call_session_model(provider, request)
    body = transport.requests[0]
    system = body["messages"][0]["content"]
    assert "recover_context" in body["messages"][1]["content"]
    assert ('"kind":"recover_context"' in system) == show_recovery
    assert ('"schema_version":2' in system) == show_recovery
    assert ('"kind":"tool_batch"' in system) == (phase == "decision")
    assert '"kind":"finish"' in system
    assert ("normal recovery quotas" in system) == (outer == 10 and show_recovery)
    encoding = tiktoken.get_encoding("weavria-test-bpe")
    assert session_counter.count(request) == 32 + sum(
        len(encoding.encode_ordinary(msg["content"])) for msg in body["messages"]
    )
    assert session_counter.session_request_bytes(request) == len(
        json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    )
    assert request.model_dump(mode="json")["current"].get("allow_context_recovery") is (
        allow if inner == 5 else None
    )


@pytest.mark.parametrize("kind", ["recover_context", "tool_batch"])
async def test_disabled_recovery_still_rejects_explicit_v2_even_for_an_ordinary_tool(
    kind: str,
) -> None:
    decision: dict[str, JsonValue] = (
        {"kind": "recover_context", "query": "earlier evidence"}
        if kind == "recover_context"
        else {
            "kind": "tool_batch",
            "calls": [{"kind": "tool_call", "tool_name": "read", "arguments": {}}],
        }
    )
    transport = Transport(_response(json.dumps({"schema_version": 2, "decision": decision})))
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="test"), transport=transport
    )
    with pytest.raises(ModelCallError) as exc:
        await call_session_model(provider, _session_request())
    diag = exc.value.output_diagnostic
    assert diag is not None and diag.code == "unsupported_recovery" and not diag.repairable
    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    ("enabled", "explicit_version"), [(True, False), (False, False), (True, True)]
)
async def test_session_recovery_normalizes_omitted_envelope_version_only_if_enabled(
    enabled: bool,
    explicit_version: bool,
) -> None:
    # 复现源码长任务中三个完全相同的 66 字节回复。
    content = '{"decision":{"kind":"recover_context","query":"runtime/agent.py"}}'
    if explicit_version:
        content = '{"schema_version":1,' + content[1:]
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="model"), transport=Transport(_response(content))
    )
    request = _session_request()
    if enabled:
        request = request.model_copy(
            update={
                "current": ControlRequest(
                    schema_version=4, instructions="", task=request.current.task
                ),
            }
        )
    if not enabled or explicit_version:
        with pytest.raises(ModelOutputError, match="valid JSON turn"):
            await provider.generate_session(request)
        return
    turn = await provider.generate_session(request)
    assert turn.schema_version == 2
    assert turn.decision.kind == "recover_context"
    assert turn.decision.query == "runtime/agent.py"


async def test_budget_choice_round_trips_as_a_distinct_decision_and_never_as_an_empty_write() -> (
    None
):
    call = ToolCallAction(tool_name="propose_work", call_id="fresh", arguments={})
    offer = ModelTurn(
        schema_version=3, reuse_arguments_from_call_id="rejected", decision=ToolBatch(calls=(call,))
    )
    notice = AdmissionNotice(
        schema_version=8,
        reason="feedback_budget",
        proposal_sha256="a" * 64,
        proposed_calls=2,
        required_bytes=1001,
        budget_bytes=1000,
        remaining_tool_calls=3,
        recommended_max_calls=1,
        return_to_retry_alone=offer,
    )
    base = _session_request()
    request = base.model_copy(
        update={"current": base.current.model_copy(update={"control": notice})}
    )
    transport = Transport(_response('{"decision":{"kind":"finish","output":"ok"}}'))
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="test"), transport=transport
    )
    await call_session_model(provider, request)
    observed = json.loads(transport.requests[-1]["messages"][1]["content"])
    wire = observed["current"]["control"]["return_to_retry_alone"]
    assert wire == {
        "decision": {
            "kind": "retry_offered_call",
            "tool_name": "propose_work",
            "source_call_id": "rejected",
        }
    }
    transport.response = _response(json.dumps(wire))
    selected = await call_session_model(provider, request)
    assert notice.offers_turn(selected) and isinstance(selected.decision, ToolBatch)
    assert (
        selected.decision.calls[0].call_id
        == f"wvr-{sha256(request.model_dump_json().encode()).hexdigest()}-0"
    )
    # 同一格式不能访问别的提案,也不能夹带参数。选择离开本轮控制视图即失效。
    with pytest.raises(ModelCallError):
        await call_session_model(provider, base)
    changes: tuple[dict[str, JsonValue], ...] = (
        {"source_call_id": "elsewhere"},
        {"tool_name": "other"},
        {"arguments": {"notes": []}},
    )
    for change in changes:
        transport.response = _response(json.dumps({"decision": {**wire["decision"], **change}}))
        with pytest.raises(ModelCallError):
            await call_session_model(provider, request)
    transport.response = _response(ModelTurn(decision=ToolBatch(calls=(call,))).model_dump_json())
    with pytest.raises(ModelCallError) as empty:
        await call_session_model(provider, request)
    assert empty.value.output_diagnostic and empty.value.output_diagnostic.repairable
    # 明确表达空列表仍按工具正常语义校验。无通知时也保留普通空参调用的行为。
    assert (await call_session_model(provider, base)).reuse_arguments_from_call_id is None
    clear = call.model_copy(update={"arguments": {"notes": []}})
    transport.response = _response(ModelTurn(decision=ToolBatch(calls=(clear,))).model_dump_json())
    decision = (await call_session_model(provider, request)).decision
    assert isinstance(decision, ToolBatch) and decision.calls[0].arguments == {"notes": []}


def _field_repair_request(
    phase: Literal["decision", "synthesis"] = "synthesis", *, legacy: bool = False
) -> SessionRequest:
    decision = (
        CompletionRepair(issue_codes=("field",), guidance="Return the object")
        if legacy
        else CompletionRepair.for_json_object(
            ("offset", "sources"), issue_codes=("field",), guidance="Return the object"
        )
    )
    request = _with_view(_session_request(), phase)
    notice = CompletionNotice(candidate_sha256="e" * 64, decision=decision)
    return request.model_copy(
        update={"current": request.current.model_copy(update={"control": notice})}
    )


async def test_synthesis_repair_preserves_raw_json_and_still_supports_a_finish_envelope() -> None:
    # 字段顺序、空白和原始转义属于模型交付的内容。顶层键匹配仅让它进入发布检查。
    raw = ' { "sources": ["\\u6587"], "offset": 0 }\n'
    transport = Transport(_response(raw))
    config = OpenAICompatibleConfig(model="test", json_mode=True)
    provider = OpenAICompatibleSessionProvider(config, transport=transport)
    request = _field_repair_request()
    turn = await provider.generate_session(request)
    assert isinstance(turn.decision, FinishAction) and turn.decision.output == raw
    assert (
        "return the corrected JSON object itself" in transport.requests[0]["messages"][0]["content"]
    )
    assert provider.token_counter(encoding="cl100k_base").session_request_bytes(request) == len(
        json.dumps(transport.requests[0], ensure_ascii=False, separators=(",", ":")).encode()
    )
    # 标准动作仍可传递包含额外业务字段的内容,校验继续由原发布策略负责。
    nested = '{"offset":0,"sources":[],"extra":"保留"}'
    transport.response = _response(json.dumps({"decision": {"kind": "finish", "output": nested}}))
    assert (await provider.generate_session(request)).decision == FinishAction(output=nested)


@pytest.mark.parametrize(
    "raw",
    [
        '{"offset":0}',
        '{"offset":0,"sources":[],"extra":1}',
        '{"offset":0,"sources":[],"offset":1}',
        '{"offset":0,"sources":[{"x":1,"x":2}]}',
        '{"offset":NaN,"sources":[]}',
        '{"offset":0,"sources":[]',
        '```json\n{"offset":0,"sources":[]}\n```',
        '{"decision":{"output":{"offset":0,"sources":[]}}}',
    ],
)
async def test_direct_repair_requires_complete_unambiguous_json(raw: str) -> None:
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="test"), transport=Transport(_response(raw))
    )
    with pytest.raises(ModelOutputError):
        await provider.generate_session(_field_repair_request())


async def test_raw_answer_is_available_only_in_the_current_typed_synthesis_repair() -> None:
    raw = '{"offset":0,"sources":[]}'
    transport = Transport(_response(raw))
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="test"), transport=transport
    )
    for request in (
        _field_repair_request("decision"),
        _field_repair_request(legacy=True),
        _with_view(_session_request(), "synthesis"),
    ):
        with pytest.raises(ModelOutputError):
            await provider.generate_session(request)
        assert (
            "return the corrected JSON object itself"
            not in transport.requests[-1]["messages"][0]["content"]
        )
    transport.response = _response(raw, finish_reason="length")
    with pytest.raises(ModelOutputError) as truncated:
        await provider.generate_session(_field_repair_request())
    assert truncated.value.diagnostic.code == "output_truncated"


@pytest.mark.parametrize("http_cap", [None, 2500])
def test_synthesis_feedback_ceiling_covers_both_repair_encodings(http_cap: int | None) -> None:
    config = OpenAICompatibleConfig(model="test", max_request_bytes=http_cap)
    counter = OpenAICompatibleSessionProvider(config, transport=Transport(None)).token_counter(
        encoding="cl100k_base"
    )
    # 实时报文随通知变化。为下一步预留的硬容量必须能覆盖提示切回另一种格式。
    old, new = _field_repair_request(legacy=True), _field_repair_request()
    assert counter.session_request_bytes(old) != counter.session_request_bytes(new)
    assert counter.request_byte_ceiling(4096, request=old) == counter.request_byte_ceiling(
        4096, request=new
    )


async def test_task_declared_object_preserves_text_and_refuses_ambiguous_replies() -> None:
    # 两种协议收到完全相同的供应商字节。只让已声明字段的宿主获得候选。
    raw = ' { "sources": ["\\u6587", "a\\tb"], "offset": 1e2 }\n'
    transport = Transport(_response(raw))
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="test"), transport=transport
    )
    base = _session_request()
    task = TaskInput(schema_version=2, goal="report", json_object_fields=("sources", "offset"))
    typed = base.model_copy(update={"current": base.current.model_copy(update={"task": task})})
    with pytest.raises(ModelOutputError) as legacy:
        await provider.generate_session(base)
    assert legacy.value.diagnostic.code == "schema_mismatch"
    for request in (typed, _with_view(typed, "decision"), _with_view(typed, "synthesis")):
        transport.response = _response(raw)
        turn = await provider.generate_session(request)
        assert turn.decision == FinishAction(output=raw)
        assert "current.task.json_object_fields" in transport.requests[-1]["messages"][0]["content"]
        transport.response = _response('{"decision":{"kind":"finish","output":"limited"}}')
        assert (await provider.generate_session(request)).decision == FinishAction(output="limited")
    for bad in (
        '{"sources":[]}',
        '{"sources":[],"offset":0,"extra":1}',
        '{"sources":[{"x":0,"x":1}],"offset":0}',
        '{"sources":[],"offset":NaN}',
        '{"sources":[],"offset":1',
        "```json\n" + raw + "```",
        '{"sources":[],"offset":0,"decision":{"kind":"finish"}}',
    ):
        transport.response = _response(bad)
        with pytest.raises(ModelOutputError):
            await provider.generate_session(typed)
    for reason in ("length", "content_filter", None, "other"):
        transport.response = _response(raw, finish_reason=reason)
        with pytest.raises(ModelOutputError):
            await provider.generate_session(typed)


async def test_current_synthesis_field_repair_takes_precedence_over_task_encoding() -> None:
    base = _session_request()
    task = TaskInput(schema_version=2, goal="report", json_object_fields=("summary",))
    typed = _with_view(
        base.model_copy(update={"current": base.current.model_copy(update={"task": task})}),
        "synthesis",
    )
    notice = _field_repair_request().current.control
    repair = typed.model_copy(
        update={"current": typed.current.model_copy(update={"control": notice})}
    )
    provider = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="test"),
        transport=(wire := Transport(_response('{"summary":"ok"}'))),
    )
    with pytest.raises(ModelOutputError):
        await provider.generate_session(repair)
    assert (
        "current.control.decision.json_object_fields" in wire.requests[-1]["messages"][0]["content"]
    )
    wire.response = _response('{"sources":[],"offset":0}')
    assert (await provider.generate_session(repair)).decision == FinishAction(
        output='{"sources":[],"offset":0}'
    )
    counter = provider.token_counter(encoding="cl100k_base")
    assert counter.request_byte_ceiling(4096, request=typed) == counter.request_byte_ceiling(
        4096, request=repair
    )
