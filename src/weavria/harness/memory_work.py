"""在同一知识快照上重新核对由记忆原件派生的工具结果。"""

import json
import re
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from weavria.core import (
    CompletionAccept,
    CompletionDecision,
    CompletionRepair,
    ErrorCategory,
    TaskInput,
    task_view_digest,
)
from weavria.memory import (
    MemoryAccess,
    MemoryAccessError,
    MemoryQuery,
    MemoryRetrievalSnapshot,
    MemoryScope,
    MemoryVersion,
)
from weavria.runtime import CompletionContext
from weavria.tools import ToolContext, ToolDescriptor, ToolFault, TypedTool

from .memory_retrieval import MemorySnapshotReader


class _Predicate(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    predicate: str = Field(pattern=r"^[a-z][a-z0-9_]{0,23}$")


class _Fact(_Predicate):
    value: str
    version_sha256: str


def _fact(version: MemoryVersion) -> _Fact | None:
    a = version.assertion
    if version.status != "active" or a.qualifiers or not isinstance(a.value, str):
        return None
    return _Fact(
        predicate=a.predicate,
        value=a.value,
        version_sha256=task_view_digest(version.model_dump(mode="json")),
    )


def _strings(pairs: list[tuple[str, object]]) -> dict[str, str]:
    values: dict[str, str] = {}
    for field, value in pairs:
        if field in values or not isinstance(value, str):
            raise ValueError("expected unique string-valued fields")
        values[field] = value
    return values


class MemoryWorkPolicy:
    """核验一个主体的多项字符串结果。每个字段名同时指定一项语义记忆的谓词。

    宿主注册 read_tool() 和一个按给定原件计算 value 字段的只读工具。
    completion 使用本策略逐项验收。遇到争议或缺失时返回纠错。存储故障和取消交给 Runtime。
    """

    def __init__(
        self,
        reader: MemorySnapshotReader,
        *,
        access: MemoryAccess,
        scope: MemoryScope,
        subject: str,
        valid_at: datetime,
        task: TaskInput,
        producer: ToolDescriptor,
    ) -> None:
        self._task = TaskInput.model_validate(task)
        fields = self._task.json_object_fields
        if not 1 <= len(fields) <= 4 or any(
            not re.fullmatch(r"[a-z][a-z0-9_]{0,23}", f) for f in fields
        ):
            raise ValueError("expected one to four short predicate fields")
        inputs = producer.input_schema.get("properties")
        outputs = producer.output_schema.get("properties")
        if (
            not isinstance(inputs, dict)
            or set(inputs) != {"source"}
            or producer.input_schema.get("required") != ["source"]
            or not isinstance(inputs["source"], dict)
            or inputs["source"].get("type") != "string"
            or not isinstance(outputs, dict)
            or not isinstance(value_schema := outputs.get("value"), dict)
            or value_schema.get("type") != "string"
            or producer.name == "read_task_fact"
            or producer.behavior != "read_only"
            or producer.idempotency != "replay_safe"
            or producer.artifact_read_inputs != ("source",)
        ):
            raise ValueError(
                "producer must read one source artifact replay-safely and return a text value"
            )
        self._producer = producer.name
        self._producer_version = producer.version
        self._reader = reader
        self._access = MemoryAccess.model_validate(access)
        if scope not in self._access.readable_scopes:
            raise MemoryAccessError("no exact memory scope grant")
        self._query = MemoryQuery(scope=scope, subject=subject, valid_at=valid_at)
        self.version = "memory-work/1-" + task_view_digest(
            [
                self._task.model_dump(mode="json"),
                self._access.model_dump(mode="json"),
                self._query.model_dump(mode="json"),
                producer.model_dump(mode="json"),
            ]
        )

    async def _facts(self, query: MemoryQuery) -> dict[str, _Fact]:
        snapshot = MemoryRetrievalSnapshot.model_validate(
            await self._reader.retrieval_snapshot(self._access, query)
        )
        if snapshot.query != query:
            raise ValueError("memory reader changed the bound query")
        # 快照包含所有可见版本。不能用 top-k 结果证明唯一性,也不能只挑无条件
        # 成员而遗漏同谓词的例外。ABA 后 recorded_head/revision 仍会改变。
        selected: dict[str, _Fact | None] = {}
        for version in snapshot.versions:
            key = version.assertion.predicate
            if version.assertion.kind == "semantic" and key in self._task.json_object_fields:
                selected[key] = None if key in selected else _fact(version)
        return {key: fact for key, fact in selected.items() if fact is not None}

    def read_tool(self) -> TypedTool[_Predicate, _Fact]:
        """生成绑定同一授权、主体和有效时间的记忆读取工具。"""

        async def read(args: _Predicate, ctx: ToolContext) -> _Fact:
            if args.predicate not in self._task.json_object_fields:
                raise ToolFault(ErrorCategory.POLICY_DENIED, "Predicate outside the task contract")
            facts = await self._facts(self._query.model_copy(update={"predicate": args.predicate}))
            if args.predicate not in facts:
                raise ToolFault(
                    ErrorCategory.SOURCE_UNAVAILABLE, "Require one active unconditional text fact"
                )
            return facts[args.predicate]

        return TypedTool(
            name="read_task_fact",
            version=self.version,
            description=(
                "Read the current fact for a task field. Pass its artifact ID as source "
                "to the result tool."
            ),
            input_type=_Predicate,
            output_type=_Fact,
            execute=read,
            sensitivity="private",
            artifact_read_inputs=(),
        )

    async def verify(self, context: CompletionContext) -> CompletionDecision:
        """在一次快照内检查全部分支。反馈记录待修字段与可复用回执。"""
        if context.task != self._task:
            return CompletionRepair(
                issue_codes=("memory_task_changed",),
                guidance="Use the contract for this task revision.",
            )
        text = context.candidate.output
        fields = self._task.json_object_fields
        try:
            if len(text) > 65536 or len(text.encode()) > 65536:
                raise ValueError("candidate too large")
            answers = json.loads(text, object_pairs_hook=_strings)
            if not isinstance(answers, dict) or answers.keys() != set(fields):
                raise ValueError("unexpected fields")
        except (ValueError, RecursionError):
            return CompletionRepair(
                issue_codes=("memory_output_shape",),
                guidance="Return a JSON object with exactly the requested text fields.",
            )

        facts = await self._facts(self._query)
        # 只按事实本身的版本关联。作用域 head 前进不使未变分支失效。索引存
        # (原件 ID -> 谓词、生产调用 ID),后续结果必须能沿真实读取边返回该原件。
        roots: dict[str, tuple[str, str]] = {}
        results: dict[str, dict[str, str]] = {key: {} for key in fields}
        count = size = 0
        for record in context.records:
            auth, ref = record.authorization, record.artifact
            if (
                auth is None
                or not auth.allowed
                or ref is None
                or record.poll_after_seconds is not None
            ):
                continue
            name = record.exchange.action.tool_name
            args = auth.normalized_arguments
            if name == "read_task_fact" and auth.tool_version == self.version:
                key = args.get("predicate")
                if not isinstance(key, str) or key not in facts or args != {"predicate": key}:
                    continue
                expected = facts[key]
            elif name == self._producer and auth.tool_version == self._producer_version:
                source = args.get("source")
                if not isinstance(source, str) or source not in roots or args != {"source": source}:
                    continue
                key, call = roots[source]
                if record.dependencies != (call,):
                    continue
                expected = None
            else:
                continue
            count += 1
            size += ref.size_bytes
            if count > 64 or size > 1024 * 1024:
                return CompletionRepair(
                    issue_codes=("memory_work_capacity",),
                    guidance="Accepted evidence exceeds the verification budget.",
                )
            body = (await context.read_artifact(ref.artifact_id)).value
            if expected is not None:
                if body == expected.model_dump(mode="json"):
                    roots[ref.artifact_id] = (key, ref.call_id)
            elif isinstance(body, dict) and isinstance(value := body.get("value"), str):
                results[key].setdefault(value, ref.call_id)

        current = {key for key, _ in roots.values()}
        actions: dict[str, list[str]] = {}
        reusable: dict[str, str] = {}  # 已匹配的交付字段 -> 对应结果回执的调用 ID
        for key in fields:
            if key not in facts or len(results[key]) > 1:
                action = "resolve conflict or missing fact"
            elif key not in current:
                action = "reread fact then recompute"
            elif not results[key]:
                action = "compute from current fact artifact"
            elif answers[key] not in results[key]:
                action = "copy existing result"
            else:
                reusable[key] = results[key][answers[key]]
                continue
            actions.setdefault(action, []).append(key)
        if actions:
            guidance = ". ".join(f"{action}: {', '.join(keys)}" for action, keys in actions.items())
            if reusable:
                # guidance 会进入控制事件。私有结果正文只通过原件的常规投影交付。
                guidance += ". Reuse verified results for: " + ", ".join(reusable)
            # 只保留每个已核验值的一份成功回执。来源闭包由现有编译器补齐。
            ids = tuple(
                call_id
                for call_id in reusable.values()
                if re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", call_id)
            )
            return CompletionRepair(
                schema_version=3 if ids else 1,
                reusable_call_ids=ids,
                issue_codes=("memory_work_recheck",),
                guidance=guidance,
            )
        return CompletionAccept(outcome="verified")
