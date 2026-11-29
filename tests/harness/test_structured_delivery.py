from pathlib import Path
from typing import Any

import pytest

from weavria.context import ContextCompilerConfig
from weavria.core import CompletionChecked, CompletionRepair, RunStatus, SessionRunEvent
from weavria.harness import AgentHarness
from weavria.models import OpenAICompatibleConfig, OpenAICompatibleSessionProvider
from weavria.runtime import JsonOutputContract, RunLimits
from weavria.tools import ToolRegistry


@pytest.mark.parametrize(
    ("raw", "accepted"), [(' {"count":2}\n', True), ('{"count":"two"}', False)]
)
async def test_one_call_raw_candidate_still_passes_through_publication_policy(
    tmp_path: Path, raw: str, accepted: bool
) -> None:
    # 同样命中顶层键,仍须经过宿主的整数字段验收。一次调用用尽后不能补一次隐式重试。
    class Transport:
        calls = 0

        async def complete(self, body: dict[str, Any]) -> object:
            self.calls += 1
            return {"choices": [{"message": {"content": raw}, "finish_reason": "stop"}]}

    wire = Transport()
    model = OpenAICompatibleSessionProvider(
        OpenAICompatibleConfig(model="test", max_output_tokens=128), transport=wire
    )
    async with AgentHarness(
        tmp_path / "session.db",
        model=model,
        tools=ToolRegistry(()),
        context=ContextCompilerConfig(window_tokens=16000, output_tokens=128),
        token_counter=model.token_counter(encoding="cl100k_base"),
        completion=JsonOutputContract({"count": "integer"}),
        limits=RunLimits(max_model_calls=1),
    ) as harness:
        await harness.create("s")
        result = await harness.send("s", "How many?", json_object_fields=("count",))
        facts = await harness.sessions.store.events("s")
    checks = [
        e.data.event.data.assessment
        for e in facts
        if isinstance(e.data, SessionRunEvent) and isinstance(e.data.event.data, CompletionChecked)
    ]
    assert len(checks) == wire.calls == 1
    assert isinstance(checks[0].decision, CompletionRepair) is not accepted
    assert result.session.report.status == (
        RunStatus.COMPLETED if accepted else RunStatus.BUDGET_EXHAUSTED
    )
    assert result.session.report.output == (raw if accepted else None)
