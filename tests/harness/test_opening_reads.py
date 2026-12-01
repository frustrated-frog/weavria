"""冻结任务与工具 Schema,独立核对覆盖选择及实际 SQLite 交付路径。"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from examples import opening_source_reads
from examples.opening_source_reads import Empty, trial
from weavria.core import ErrorCategory, FinishAction, ModelTurn, ToolBatch, ToolCallAction
from weavria.harness import InformationRequirement, OpeningReadPlanner
from weavria.models import FakeSessionProvider, OpenAICompatibleTokenCounter
from weavria.tools import ToolContext, ToolFault, ToolRegistry, TypedTool


class Wide(BaseModel):
    a: str
    b: str
    c: str
    d: str


class Left(BaseModel):
    a: str
    b: str
    e: str
    optional: str = ""


class Right(BaseModel):
    c: str
    d: str
    f: str = Field(alias="f/x~")


class Query(BaseModel):
    path: str


def tool[I: BaseModel, O: BaseModel](
    name: str,
    inputs: type[I],
    output: type[O],
    *,
    behavior: Literal["read_only", "side_effect"] = "read_only",
    approval: bool = False,
) -> TypedTool[I, O]:
    async def unused(args: I, ctx: ToolContext) -> O:
        raise AssertionError("planning must not execute a tool")

    return TypedTool(
        name=name,
        version="1",
        description="test source",
        input_type=inputs,
        output_type=output,
        execute=unused,
        behavior=behavior,
        approval_required=approval,
    )


def need(names: tuple[str, ...], pointers: tuple[str, ...]) -> InformationRequirement:
    return InformationRequirement(
        need_id="one",
        description="collect fields",
        source="external",
        capability_names=names,
        required_fields=pointers,
        origin_ref="goal",
    )


def test_two_complementary_sources_beat_largest_single_source() -> None:
    # 宽表先取只能覆盖五项。两个较窄来源能覆盖全部六项,包含转义 JSON Pointer。
    tools = (tool("wide", Empty, Wide), tool("left", Empty, Left), tool("right", Empty, Right))
    names = tuple(t.descriptor.name for t in tools)
    fields = ("a", "b", "c", "d", "e", "f/x~")
    contract = need(names, ("/a", "/b", "/c", "/d", "/e", "/f~1x~0"))
    for order in (tools, tuple(reversed(tools))):
        plan = OpeningReadPlanner(ToolRegistry(order), max_reads=2)
        assert plan.select(fields, (contract,), names) == ("left", "right")
        assert plan.select(("a", "b"), (contract,), names) == ("left",)
        assert plan.select(fields, (contract,), ("wide",)) == ("wide",)
    # 仅有这两个互补来源时,等待首读无法改善故障后的选源,仍推荐同批。
    adaptive = OpeningReadPlanner(ToolRegistry(tools), max_reads=2, contingent=True)
    assert adaptive.select(fields, (contract,), ("left", "right")) == ("left", "right")
    single = OpeningReadPlanner(ToolRegistry(tools), max_reads=1)
    assert single.select(fields, (contract,), names) == ("wide",)


def test_ineligible_sources_and_ambiguous_fields_are_excluded() -> None:
    registry = ToolRegistry(
        (
            tool("ok", Empty, Left),
            tool("write", Empty, Wide, behavior="side_effect"),
            tool("query", Query, Wide),
            tool("restricted", Empty, Wide, approval=True),
        )
    )
    names = tuple(d.name for d in registry.descriptors)
    plan = OpeningReadPlanner(registry, max_reads=2)
    contract = need(names, ("/a", "/d", "/optional"))
    assert plan.select(("d", "optional"), (contract,), names) == ()
    assert plan.select(("a",), (contract,), names) == ("ok",)
    assert plan.select(("a",), (need(("query",), ("/a",)),), names) == ()
    other = contract.model_copy(update={"need_id": "second", "freshness": "current"})
    assert plan.select(("a",), (contract, other), names) == ()
    assert plan.select(("a",), (other,), names) == ()
    with pytest.raises(ValueError):
        OpeningReadPlanner(registry, max_reads=3)


@pytest.mark.parametrize(
    ("case", "fixed", "selected"),
    (
        ("release", 3, {"read_lock", "read_project"}),
        ("environment", 2, {"read_lock", "read_interpreter"}),
    ),
)
async def test_opening_recommendation_and_delivered_evidence(
    case: str,
    fixed: int,
    selected: set[str],
    tmp_path: Path,
    session_counter: OpenAICompatibleTokenCounter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 脱离 Git 历史和在线分词表运行契约测试。真实归档由实验入口读取。
    blobs = {
        "pyproject.toml": b'[project]\nversion="0.0.0"\nrequires-python=">=3.12"',
        "uv.lock": b'revision=3\nrequires-python=">=3.12"',
        ".python-version": b"3.12",
    }
    monkeypatch.setattr(opening_source_reads, "blob", blobs.__getitem__)
    baseline = await trial(tmp_path / "fixed.db", case, "fixed", None, counter=session_counter)
    planned = await trial(tmp_path / "plan.db", case, "planned", None, counter=session_counter)
    assert baseline["status"] == planned["status"] == "completed"
    assert baseline["visible_fields"] == baseline["delivered_fields"] == fixed
    assert baseline["hints"] == [None, None]
    assert planned["visible_fields"] == planned["delivered_fields"] == 3
    # 模型首轮从真实任务视图取得建议,交付请求只携带已经返回的依据。
    assert planned["hints"] == [sorted(selected), None]
    assert planned["reads"] == sorted(selected)
    for name in ("plan", "fixed"):
        with closing(sqlite3.connect(tmp_path / f"{name}.db")) as db:
            stored = json.loads(db.execute("SELECT config FROM runs").fetchone()[0])
        if name == "plan":
            assert "+opening-reads/1:2:" in stored["task_model_projector_version"]
        else:
            assert "task_model_projector_version" not in stored


async def test_suggested_source_that_fails_cannot_support_a_lucky_answer(
    tmp_path: Path,
    session_counter: OpenAICompatibleTokenCounter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def read(name: str) -> bytes:
        if name == "uv.lock":
            return b'revision=3\nrequires-python=">=3.12"'
        raise ToolFault(ErrorCategory.TOOL_FAILURE, "source unavailable")

    monkeypatch.setattr(opening_source_reads, "blob", read)
    names = ("read_interpreter", "read_lock")
    scripted = FakeSessionProvider(
        (
            ModelTurn(
                decision=ToolBatch(
                    calls=tuple(ToolCallAction(call_id=n, tool_name=n, arguments={}) for n in names)
                )
            ),
            ModelTurn(
                decision=FinishAction(output=json.dumps(opening_source_reads.CASES["environment"]))
            ),
        )
    )
    actual = await trial(
        tmp_path / "failed.db", "environment", "planned", scripted, counter=session_counter
    )
    assert actual["hints"] == [list(names), None]
    assert actual["reads"] == list(names) and actual["status"] == "completed"
    assert actual["visible_fields"] == actual["delivered_fields"] == 2
