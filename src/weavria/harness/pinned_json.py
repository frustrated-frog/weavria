"""由本轮清单确定适用原件,核验指定 JSON 字段的值与逐字引文。"""

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from weavria.core import (
    CompletionAccept,
    CompletionDecision,
    CompletionRepair,
    JsonPointer,
    TaskInput,
    task_view_digest,
)
from weavria.runtime import CompletionContext


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate member")
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("invalid JSON number")


def _decoder() -> json.JSONDecoder:
    return json.JSONDecoder(
        object_pairs_hook=_unique, parse_float=Decimal, parse_constant=_reject_constant
    )


_SPACE = re.compile(r"[ \t\n\r]*")


def _skip(text: str, pos: int) -> int:
    match = _SPACE.match(text, pos)
    assert match is not None
    return match.end()


def _field(text: str, pointer: str) -> tuple[str, Any]:
    """定位成员原串。对象保留键、冒号及空白,数组元素保留值本身。"""
    # 先检查完整文档,包括目标之后的重复键和非法尾随内容。随后只跳过路径外的
    # 完整兄弟值,沿目标路径逐层下降。两次扫描均为线性,引号和转义由 JSON 解码器处理。
    decoder = _decoder()
    decoder.decode(text)
    pos = _skip(text, 0)
    start = pos
    for token in pointer[1:].split("/"):
        name = token.replace("~1", "/").replace("~0", "~")
        container = text[pos]
        if container not in "{[":
            raise ValueError("pointer crosses scalar")
        pos = _skip(text, pos + 1)
        index = 0
        while text[pos] not in "}]":
            start = pos
            if container == "{":
                key, end = decoder.raw_decode(text, pos)
                pos = _skip(text, _skip(text, end) + 1)
            else:
                key = str(index)
            if key == name:
                break
            _, end = decoder.raw_decode(text, pos)
            pos = _skip(text, end)
            if text[pos] == ",":
                pos = _skip(text, pos + 1)
            index += 1
        else:
            raise ValueError("pointer missing")
    value, end = decoder.raw_decode(text, pos)
    return text[start:end], value


class _Rejected(ValueError):
    def __init__(self, code: str, guidance: str) -> None:
        self.repair = CompletionRepair(issue_codes=(code,), guidance=guidance)
        super().__init__(code)


class _Citation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    source: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    value: str | bool | int | Decimal | None
    quote: str

    @classmethod
    def from_output(cls, output: str) -> "_Citation":
        try:
            if len(output) > 65536 or len(output.encode()) > 65536:
                raise ValueError("candidate too large")
            return cls.model_validate(_decoder().decode(output))
        except (ValueError, RecursionError, InvalidOperation) as exc:
            raise _Rejected(
                "citation_shape", "Return source, sha256, scalar value and verbatim quote."
            ) from exc


class _Pin(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @classmethod
    def from_manifest(cls, manifest: str, pointer: str) -> "_Pin":
        try:
            _, entry = _field(manifest, pointer)
            return cls.model_validate(entry)
        except (ValueError, RecursionError, InvalidOperation) as exc:
            raise _Rejected(
                "citation_manifest_invalid",
                "Check the requested entry in the authoritative manifest.",
            ) from exc


class PinnedJsonFieldPolicy(BaseModel):
    """检查单个 JSON 标量交付。权威读取器以 path 为唯一参数,返回 path、text、sha256。

    manifest_pointer 指向含 path、sha256 的清单条目。field_pointer 指向被引用的字段。
    只消费本 Run 成功获准的读取。存储失败、超时与取消沿 Runtime 既有边界传播。
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    task: TaskInput
    reader: str = Field(min_length=1, max_length=128)
    reader_version: str = Field(min_length=1, max_length=128)
    manifest_path: str = Field(min_length=1, max_length=512)
    manifest_pointer: JsonPointer = Field(min_length=1, max_length=512)
    field_pointer: JsonPointer = Field(min_length=1, max_length=512)

    @field_validator("manifest_pointer", "field_pointer")
    @classmethod
    def bounded_depth(cls, value: str) -> str:
        if value.count("/") > 32:
            raise ValueError("pointer exceeds 32 levels")
        return value

    @property
    def version(self) -> str:
        return "pinned-json-field/1-" + task_view_digest(self.model_dump(mode="json"))

    async def verify(self, context: CompletionContext) -> CompletionDecision:
        """要求清单、原件、字段值和引文同时成立,否则产生可供下一次模型决策使用的纠错。"""
        try:
            await self._check(context)
        except _Rejected as error:
            return error.repair
        return CompletionAccept(outcome="verified")

    async def _check(self, context: CompletionContext) -> None:
        if context.task != self.task:
            raise _Rejected(
                "citation_task_changed", "Use a citation contract for this task revision."
            )
        answer = _Citation.from_output(context.candidate.output)
        records = context.records
        count = total = 0

        async def documents(path: str) -> list[tuple[str, str]]:
            nonlocal count, total
            originals: list[tuple[str, str]] = []
            for record in records:
                auth, ref = record.authorization, record.artifact
                if (
                    ref is None
                    or record.poll_after_seconds is not None
                    or auth is None
                    or not auth.allowed
                    or record.exchange.action.tool_name != self.reader
                    or auth.tool_version != self.reader_version
                    or auth.normalized_arguments != {"path": path}
                ):
                    continue
                count += 1
                total += ref.size_bytes
                if count > 64 or total > 1024 * 1024:
                    raise _Rejected(
                        "citation_budget",
                        "The accepted source set exceeds the verification budget.",
                    )
                snap = await context.read_artifact(ref.artifact_id)
                body = snap.value
                if isinstance(body, dict) and body.get("path") == path:
                    text = body.get("text")
                    if isinstance(text, str):
                        sha = hashlib.sha256(text.encode()).hexdigest()
                        if sha == body.get("sha256"):
                            originals.append((sha, text))
                            continue
                raise _Rejected(
                    "citation_reader_mismatch",
                    "Require a complete reader result with matching path and text digest.",
                )

            return originals

        # 清单可有重复回执。不同回执在目标条目上必须一致,不能按读取顺序选最新一个。
        pins = [
            _Pin.from_manifest(manifest, self.manifest_pointer)
            for _, manifest in await documents(self.manifest_path)
        ]
        if not pins:
            raise _Rejected(
                "citation_manifest_missing",
                "Read the authoritative manifest for the requested edition.",
            )
        pin = pins[0]
        if any(entry != pin for entry in pins[1:]):
            raise _Rejected(
                "citation_manifest_conflict",
                "Accepted manifests disagree. Resolve this edition before publication.",
            )
        if (answer.source, answer.sha256) != (pin.path, pin.sha256):
            raise _Rejected(
                "citation_wrong_edition",
                "Use the path and SHA-256 selected by the requested manifest entry. "
                "Check both value and quote in that edition.",
            )

        # 外层 Artifact 摘要绑定整份工具回执。清单中的摘要单独约束 UTF-8 正文,
        # 即使同一路径先后返回不同版本,也只有内容匹配的那一份能为答案作证。
        original = None
        for actual, text in await documents(pin.path):
            if actual == pin.sha256:
                original = text
        if original is None:
            raise _Rejected(
                "citation_source_missing",
                "Read the original whose path and content digest match the manifest.",
            )
        try:
            quote, value = _field(original, self.field_pointer)
            if isinstance(value, (dict, list)):
                raise ValueError("field is not scalar")
        except (ValueError, RecursionError, InvalidOperation) as exc:
            raise _Rejected(
                "citation_field_missing",
                "Require an unambiguous scalar at the requested pointer in this edition.",
            ) from exc
        # JSON 把布尔量与数字区分,Python 却认定 True == 1。小数使用 Decimal,
        # 以免把相邻的高精度值舍入为同一结论。原串独立核对,不能重新序列化替代引文。
        if isinstance(value, bool) != isinstance(answer.value, bool) or answer.value != value:
            raise _Rejected(
                "citation_value_mismatch",
                "Read the scalar at the requested pointer in the manifest-selected original.",
            )
        if answer.quote != quote:
            raise _Rejected(
                "citation_quote_mismatch",
                "Copy the exact JSON member at the requested pointer, including key and value. "
                "For an array element copy its value token.",
            )
