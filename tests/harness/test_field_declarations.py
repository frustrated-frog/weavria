"""对照同一选择的两种写法,再从真实组装入口检查简写的执行后果。"""

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import JsonValue

from examples import opening_source_reads as audit
from examples.required_read_evaluation import execution_shape, fixtures
from weavria.context import ModelRequestContextCompiler, ModelRequestContextConfig
from weavria.core import (
    ErrorCategory,
    Message,
    MessageRole,
    ModelRequest,
    ModelResponse,
    ToolCallAction,
)
from weavria.harness import (
    CapabilityNeed,
    CompletionCriterion,
    InformationNeed,
    ModelTaskInterpreter,
    TaskFrame,
    TaskSpecification,
    TaskUnderstandingEngine,
    TaskUnderstandingError,
)
from weavria.models import FakeModelProvider, OpenAICompatibleTokenCounter


def action(args: dict[str, JsonValue]) -> ModelResponse:
    return ModelResponse(
        action=ToolCallAction(
            call_id="decision", tool_name="declare_task_specification", arguments=args
        )
    )


def short() -> dict[str, JsonValue]:
    return {
        "bindings": [
            {
                "fields": ["room", "start_time"],
                "sources": ["read_room_board", "read_program"],
                "completion_mode": "report_findings",
            }
        ],
        "required_capabilities": ["read_room_board", "read_program"],
        "required_reads": [{"source": "read_room_board", "instruction": 0}],
    }


def full() -> dict[str, JsonValue]:
    case, _ = fixtures()[3]
    return TaskSpecification(
        route="execute",
        intent=case.task.goal,
        goal=case.task.goal,
        information_needs=tuple(
            InformationNeed(
                description=k,
                source="external",
                freshness="stable",
                required_fields=("/" + k,),
                capability_names=("read_room_board", "read_program"),
                completion_mode="report_findings",
            )
            for k in ("room", "start_time")
        ),
        capability_needs=tuple(
            CapabilityNeed(name=n, purpose="Read from " + n, necessity="required")
            for n in ("read_program", "read_room_board")
        ),
        completion_criteria=(
            CompletionCriterion(kind="response", description="Report the requested fields"),
            CompletionCriterion(
                schema_version=2,
                kind="required_read",
                capability="read_room_board",
                description=case.task.constraints[0],
            ),
            CompletionCriterion(
                kind="capability_result",
                capability="read_program",
                description="Obtain the required result from read_program",
            ),
        ),
    ).model_dump(mode="json", exclude_unset=True)


async def prepare(
    provider: FakeModelProvider,
    *,
    compact: bool = True,
    history: tuple[Message, ...] = (),
    duration: float = 5,
) -> TaskFrame:
    case, registry = fixtures()[3]
    engine = TaskUnderstandingEngine(
        ModelTaskInterpreter(provider, compact_field_declarations=compact), max_duration=duration
    )
    return (
        await engine.prepare(task=case.task, input_id=case.case_id, tools=registry, history=history)
    ).record.frame


async def test_same_choices_produce_identical_requirements_and_obligations() -> None:
    small, large = short(), full()
    a = await prepare(FakeModelProvider((action(small),)))
    b = await prepare(FakeModelProvider((action(large),)), compact=False)
    assert (
        a.specification == b.specification
        and a.requirements == b.requirements
        and a.obligations == b.obligations
    )
    assert execution_shape(a) == execution_shape(b)
    assert a.interpreter_version != b.interpreter_version

    def size(declaration: dict[str, JsonValue]) -> int:
        return len(json.dumps(declaration, ensure_ascii=False, separators=(",", ":")).encode())

    assert size(small) < size(large) / 2
    assert {o.capability_name for o in a.obligations if o.required_read} == {"read_room_board"}


@pytest.mark.parametrize(
    "change",
    [
        {"bindings": [{"fields": ["room"], "sources": ["read_program"]}]},
        {"bindings": [{"fields": ["room", "room", "start_time"], "sources": ["read_program"]}]},
        {"bindings": [{"fields": ["room", "start_time"], "sources": ["unknown"]}]},
        {"required_capabilities": ["read_program", "read_program"]},
        {"required_reads": [{"source": "read_room_board", "instruction": -1}]},
        {"required_reads": [{"source": "read_room_board", "instruction": True}]},
        {"required_reads": [{"source": "read_room_board", "instruction": "from the catalogue"}]},
        {"required_reads": [{"source": "read_calendar", "instruction": 0}]},
        {"route": "direct"},
    ],
)
async def test_bad_binding_or_user_reference_requires_correction(
    change: dict[str, JsonValue],
) -> None:
    model = FakeModelProvider((action(short() | change), action(short())))
    frame = await prepare(model)
    assert len(model.requests) == 2 and "bindings" in model.requests[-1].instructions
    assert frame.specification.required_read_sources == {"read_room_board"}


async def test_fallback_uses_the_shared_attempt_budget_and_preserves_history() -> None:
    model = FakeModelProvider((action({"use_full": True}), action(full())))
    assert (await prepare(model)).specification.route == "execute"
    assert len(model.requests) == 2
    assert (
        "use_full" in model.requests[0].instructions
        and "use_full" not in model.requests[1].instructions
    )
    case, _ = fixtures()[3]
    assert case.task.goal == model.requests[1].task.goal
    # 通用声明本身出错时没有第三次尝试;内容近似的退回标记也不能绕开简写解析。
    markers: tuple[dict[str, JsonValue], ...] = ({"use_full": True}, {"use_full": 1})
    for first in markers:
        rejected = FakeModelProvider((action(first), action({})))
        with pytest.raises(TaskUnderstandingError):
            await prepare(rejected)
        assert len(rejected.requests) == 2
        assert ("use_full" not in rejected.requests[1].instructions) == (first["use_full"] is True)
    exact = FakeModelProvider((action(full()),))
    await prepare(exact, history=(Message(role=MessageRole.USER, content="Earlier context"),))
    assert len(exact.requests) == 1 and "use_full" not in exact.requests[0].instructions


async def test_full_fallback_must_fit_before_a_second_model_dispatch(
    session_counter: OpenAICompatibleTokenCounter,
) -> None:
    case, tools = fixtures()[3]
    provider = FakeModelProvider((action({"use_full": True}),))
    compiler = ModelRequestContextCompiler(
        ModelRequestContextConfig(
            window_tokens=32000,
            output_tokens=session_counter.output_tokens,
            max_request_bytes=7000,
            max_history_bytes=1000,
        ),
        session_counter,
    )
    engine = TaskUnderstandingEngine(
        ModelTaskInterpreter(provider, context_compiler=compiler, compact_field_declarations=True)
    )
    with pytest.raises(TaskUnderstandingError) as exc:
        await engine.prepare(task=case.task, input_id=case.case_id, tools=tools, history=())
    assert exc.value.error.category == ErrorCategory.CONTEXT_BUDGET_EXCEEDED
    assert len(provider.requests) == 1 and "use_full" in provider.requests[0].instructions
    last = exc.value.attempts[-1]
    assert last.attempt == 2 and last.request is not None and not last.request.admitted


async def test_unsupported_catalogue_does_not_offer_field_declarations() -> None:
    case, _ = fixtures()[3]
    # 字段名称来自会议,仓库读取器的输出没有任何这些字段。通用路由仍可直接回答或澄清。
    direct = TaskSpecification(
        route="direct",
        goal=case.task.goal,
        intent="explain",
        completion_criteria=(CompletionCriterion(kind="response", description="Explain"),),
    )
    model = FakeModelProvider((action(direct.model_dump(mode="json")),))
    engine = TaskUnderstandingEngine(ModelTaskInterpreter(model, compact_field_declarations=True))
    prepared = await engine.prepare(
        task=case.task, input_id=case.case_id, tools=audit.registry(), history=()
    )
    assert (
        "use_full" not in model.requests[0].instructions
        and prepared.record.frame.specification == direct
    )


class BlockingFallback(FakeModelProvider):
    def __init__(self) -> None:
        super().__init__((action({"use_full": True}),))
        self.started = asyncio.Event()
        self.cleaned = asyncio.Event()

    async def generate(self, request: ModelRequest) -> ModelResponse:
        if not self.requests:
            return await super().generate(request)
        self.started.set()
        try:
            await asyncio.get_running_loop().create_future()
        finally:
            self.cleaned.set()
        raise AssertionError("unreachable")


@pytest.mark.parametrize("expires", [False, True])
async def test_fallback_releases_provider_on_deadline_or_parent_cancellation(expires: bool) -> None:
    model = BlockingFallback()
    pending = asyncio.create_task(prepare(model, duration=0.3 if expires else 5))
    await asyncio.wait_for(model.started.wait(), 2)
    if expires:
        with pytest.raises(TaskUnderstandingError) as exc:
            await pending
        assert exc.value.error.category == ErrorCategory.TIMEOUT
    else:
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert model.cleaned.is_set()


async def test_configured_session_reads_only_supported_fields_and_checks_the_lock(
    tmp_path: Path, session_counter: OpenAICompatibleTokenCounter, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {
        "pyproject.toml": b'[project]\nversion="0.0.0"\nrequires-python=">=3.12"',
        "uv.lock": b'revision=3\nrequires-python=">=3.12"',
    }
    monkeypatch.setattr(audit, "blob", files.__getitem__)
    quote = "Even for a partial answer, you must check the lock file for its revision."
    args: dict[str, JsonValue] = {
        "bindings": [
            {
                "fields": ["project_version", "requires_python"],
                "sources": ["read_project", "read_project_copy"],
            },
            {"fields": ["lock_revision"], "sources": ["read_lock"]},
        ],
        "required_capabilities": ["read_project", "read_lock"],
        "required_reads": [{"source": "read_lock", "instruction": quote}],
    }
    # 工具都在目录内,但第一个错误声明把清单字段也交给了只产出锁文件字段的读取器。
    bad: dict[str, JsonValue] = {
        **args,
        "bindings": [
            {
                "fields": list(audit.CASES["release"]),
                "sources": ["read_lock", "read_project", "read_project_copy"],
            }
        ],
    }
    model = FakeModelProvider((action(bad), action(args)))
    result = await audit.trial(
        tmp_path / "audit.db",
        "release",
        "planned",
        None,
        counter=session_counter,
        scenario="healthy",
        source_priority="required",
        interpreter=model,
        compact_field_declarations=True,
    )
    assert len(model.requests) == 2 and "use_full" in model.requests[0].instructions
    reads = result["reads"]
    assert reads in (["read_lock", "read_project"], ["read_project", "read_lock"])
    assert result["status"] == "completed" and result["delivered_fields"] == 3
