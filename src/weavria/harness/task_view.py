"""Deterministic task definition and bounded progress for model consumption."""

import hashlib
import json
from typing import Literal

from pydantic import JsonValue

from weavria.core import (
    ApplicationObservation,
    ErrorCategory,
    SemanticSnapshot,
    TaskInput,
    TaskModelView,
    TaskModelViewSource,
    ToolRecord,
    task_view_digest,
)

from .context import (
    MATERIAL_HINT_BYTES,
    SOURCE_READ_HINT_BYTES,
    pending_material,
    pending_source_reads,
)
from .continuation_evidence import requirement_digest
from .located_read import repair_choices
from .opening_reads import OpeningReadPlanner
from .outcomes import capability_outcome_scope
from .requirements import EvidenceProbe, InformationRequirement, NeedStatus, load_need_ledger
from .understanding import load_task_frame
from .work import MAX_WORK_BYTES, compact_work, load_work, work_analysis_status

_GAPS = ("$freshness", "$schema", "$proof", "$scope", "$producer", "$result", "$target")
_MAX_NUMBER = 2**63 - 1


def _continuation_observation(
    observation: ApplicationObservation,
    requirements: tuple[InformationRequirement, ...],
    revision: int,
) -> dict[str, JsonValue]:
    view = observation.model_dump(mode="json")
    if (
        observation.provider != "weavria.task_continuation"
        or observation.payload_schema != "task-continuation/2"
    ):
        return view
    prior = observation.payload.get("prior_needs")
    if not isinstance(prior, list):
        return view
    active: dict[str, set[str]] = {}
    for requirement in requirements:
        active.setdefault(requirement.description, set()).add(requirement_digest(requirement))
    # 新解释更改同名需求或用户主动修订时, 历史判定不再用于当前决策。
    projected: list[JsonValue] = []
    for item in prior:
        if isinstance(item, dict) and item.get("reuse") == "reusable":
            description = item.get("description")
            if revision != 1 or (
                isinstance(description, str)
                and description in active
                and active[description] != {str(item.get("contract_sha256"))}
            ):
                item = {**item, "reuse": "recheck", "reason": "requirement_changed", "evidence": []}
        projected.append(item)
    return {**view, "payload": {**observation.payload, "prior_needs": projected}}


class TaskModelViewProjector:
    """Project accepted state without authorizing actions or manufacturing evidence."""

    version = "task-model-view/14"
    working_records_version = 1
    resume_version: str | None = None
    # 既有自定义投影器可能独立初始化并复用 project。此可选行为须显式开启。
    _source_read_handoff = False
    _opening_reads: OpeningReadPlanner | None = None

    def __init__(
        self,
        *,
        compact_work_summary: bool = False,
        material_handoff: bool = False,
        source_read_handoff: bool = False,
        opening_reads: OpeningReadPlanner | None = None,
    ) -> None:
        self._compact_work_summary = compact_work_summary
        self._material_handoff = material_handoff
        self._source_read_handoff = source_read_handoff
        self._opening_reads = opening_reads
        if compact_work_summary:
            self.version = "task-model-view/15"
        if material_handoff:
            self.version += "+material-handoff/1"
        if source_read_handoff:
            self.version += "+source-read-handoff/1"

        if opening_reads is not None:
            self.version += "+" + opening_reads.version
            self.resume_version = self.version

    def project(
        self,
        task: TaskInput,
        snapshot: SemanticSnapshot,
        *,
        phase: Literal["decision", "synthesis"],
        max_instruction_bytes: int,
    ) -> TaskModelView:
        frame = load_task_frame(snapshot.observation.payload)
        ledger = load_need_ledger(snapshot.need_ledger)
        version = snapshot.version
        task_sha256 = hashlib.sha256(task.model_dump_json().encode()).hexdigest()
        # 投影只消费同一份已接受状态。把不同轮次的 Frame、Ledger 拼起来,可能把
        # “已读取”误写成“已满足”,因此先核对版本和账本摘要,再生成模型可见内容。
        if (
            task.revision != version.task_revision
            or frame.request_anchor.task_revision != version.task_revision
            or frame.request_anchor.task_sha256 != task_sha256
            or frame.work_id != snapshot.work_id
            or ledger.work_id != snapshot.work_id
            or frame.revision != version.frame_revision
            or ledger.frame_revision != version.frame_revision
            or ledger.task_revision != version.task_revision
            or frame.capability_epoch != version.capability_epoch
            or frame.evidence_revision != version.evidence_revision
            or ledger.evidence_revision != version.evidence_revision
            or frame.need_state_sha256 != ledger.progress_sha256()
            or {need.need_id for need in frame.requirements}
            != {state.need_id for state in ledger.states}
        ):
            raise ValueError("task model projection requires one consistent semantic snapshot")

        definitions: list[JsonValue] = []
        progress: list[JsonValue] = []
        maximum: list[JsonValue] = []
        work = load_work(snapshot.working_state) if snapshot.working_state is not None else None
        analysis = work_analysis_status(ledger, work)
        # 长任务的证据条目会累积。先按身份/需求建索引, 避免每个需求都重新扫描
        # 全部 bindings 和 probes; 投影大小有界, 构建成本也不应随需求数成倍重复。
        bindings_by_id = {item.binding_id: item for item in ledger.bindings}
        probes_by_need: dict[str, list[EvidenceProbe]] = {}
        for probe in ledger.probes:
            probes_by_need.setdefault(probe.need_id, []).append(probe)
        choices = repair_choices(
            (need.need_id, need.located_read) for need in frame.requirements if need.located_read
        )
        for need in frame.requirements:
            state = ledger.state_for(need.need_id)
            bindings = [
                bindings_by_id[identity]
                for identity in dict.fromkeys(state.evidence_binding_ids)
                if identity in bindings_by_id
            ]
            probes = probes_by_need.get(need.need_id, [])
            known_gaps = tuple(dict.fromkeys((*need.required_fields, *_GAPS)))
            extra_gaps = tuple(field for field in state.missing_fields if field not in known_gaps)
            definitions.append(
                {
                    "id": need.need_id,
                    "description": need.description,
                    "required": need.required,
                    "source": need.source,
                    "freshness": need.freshness,
                    "completion_mode": need.completion_mode,
                    "minimum_proof": need.minimum_proof,
                    "required_fields": list(need.required_fields),
                    "capabilities": list(need.capability_names),
                    "depends_on": list(need.depends_on),
                    **(
                        {"located_read": need.located_read.model_dump(mode="json")}
                        if need.located_read
                        else {}
                    ),
                    **(
                        {"lookup_repair_terms": list(choices[need.need_id])}
                        if choices.get(need.need_id)
                        else {}
                    ),
                    "targets": [
                        binding.model_dump(mode="json")
                        for plan in need.evidence_match_plans
                        for binding in plan.target_bindings
                    ],
                }
            )
            # 进度不复制无限增长的 binding/probe 列表或异常原文。结果正文仍由 Compiler
            # 交付;这里只显示状态、已声明字段的缺口和明确标注的摘要,绝不声称正文已送达。
            latest = state.failures[-1] if state.failures else None
            result_kinds: list[JsonValue] = [
                item
                for item in sorted(
                    {item.result_kind for item in bindings}
                    | {
                        probe.result_kind
                        for probe in probes
                        if probe.result_kind is not None and probe.status != "not_applicable"
                    }
                )
            ]
            proof_levels: list[JsonValue] = [
                item for item in sorted({item.proof_strength for item in bindings})
            ]
            row: dict[str, JsonValue] = {
                "id": need.need_id,
                "status": state.status.value,
                "analysis": analysis.get(need.need_id),
                "missing_fields": [
                    field for field in dict.fromkeys(state.missing_fields) if field in known_gaps
                ],
                "additional_gap_count": len(extra_gaps),
                "acquisition": state.acquisition_status,
                "can_retry": state.can_retry,
                "binding_count": len(bindings),
                "probe_statuses": [item for item in sorted({probe.status for probe in probes})],
                "result_kinds": result_kinds,
                "proof_levels": proof_levels,
                "failure_count": len(state.failures),
                "latest_failure": {
                    "category": latest.category.value,
                    "retryable": latest.retryable,
                }
                if latest
                else None,
            }
            if repair := state.lookup_replan:
                row["lookup_repair"] = repair.replacement_query
            progress.append(row)
            # 最坏行使用完整的已知缺口集合和最长枚举,数值按 64 位上界计量。
            # 当前行再短,也不能拿它替代下一轮可能出现失败、空结果或冲突时的容量。
            maximum.append(
                {
                    "id": need.need_id,
                    # 修订词必为原查询的子串。预留 UTF-8 最长值及尚未选词时的 null。
                    **(
                        {"lookup_repair": need.located_read.query}
                        if need.located_read and choices.get(need.need_id)
                        else {}
                    ),
                    "status": max(NeedStatus, key=lambda item: len(item.value)).value,
                    "analysis": "finding_recorded",
                    "missing_fields": list(known_gaps),
                    "additional_gap_count": _MAX_NUMBER,
                    "acquisition": "contract_gap",
                    "can_retry": False,
                    "binding_count": _MAX_NUMBER,
                    "probe_statuses": [
                        "matched",
                        "partial",
                        "schema_mismatch",
                        "unsupported",
                        "unavailable",
                        "stale",
                        "not_applicable",
                    ],
                    "result_kinds": ["empty", "found", "not_found", "partial"],
                    "proof_levels": [
                        "scoped_semantic",
                        "scoped_structural",
                        "semantic",
                        "structural",
                    ],
                    "failure_count": _MAX_NUMBER,
                    "latest_failure": {
                        "category": max(ErrorCategory, key=lambda item: len(item.value)).value,
                        "retryable": False,
                    },
                }
            )
        definition: dict[str, JsonValue] = {
            "route": frame.specification.route,
            "interpreted_goal": frame.specification.goal,
            "resolved_outcome": frame.specification.resolved_outcome_key,
            "ambiguities": list(frame.specification.ambiguities),
            "clarification": frame.clarification_decision.question_text
            if frame.clarification_decision
            else None,
            "needs": definitions,
            "delivery_requirements": [
                {"kind": item.kind, "description": item.description, "capability": item.capability}
                for item in frame.specification.completion_criteria
            ],
            "requested_targets": [
                {
                    "need_index": index,
                    "selection": target.model_dump(mode="json"),
                    "text": target.text(task),
                }
                for index, need in enumerate(frame.specification.information_needs)
                for target in need.targets
            ],
            "navigation_context": [
                _continuation_observation(item, frame.requirements, task.revision)
                for item in frame.application_context
            ],
            "interpretation": (
                "acquired=material available, analysis pending; satisfied=semantic coverage, "
                "not answer verification. Recover omitted text by query or read_artifact. "
                "Preserve useful findings/issues with propose_work; use stable note IDs. "
                "Notes are model inference. Cite resolved source_label or original paths, "
                "not archive wrappers. Follow the original user request."
            ),
        }
        if frame.specification.required_read_sources:
            definition["required_read"] = (
                "Every required_read must contribute evidence from the named source even for "
                "partial delivery. Prioritize these reads, then maximize remaining field coverage."
            )
        if any(choices.values()):
            definition["lookup_repair_contract"] = (
                "When lookup_repair is null, the original lookup returned no candidates. "
                "Try a listed lookup_repair_term that describes the requested source. "
                "A term must locate one identifier containing that term. When lookup_repair "
                "has a selected term and material is missing, read the full returned identifier."
            )
        progress_payload: dict[str, JsonValue] = {"needs": progress}
        opening_active = bool(self._opening_reads and task.json_object_fields)
        if opening_active and self._opening_reads and self._opening_reads.contingent:
            definition["read_planning"] = (
                "An opening suggestion may save a call until a read settles. "
                "suggested_last_read estimates how many missing requested fields a visible source "
                "could supply with the remaining call. Verify values from returned evidence."
            )
        if (
            opening_active
            and self._opening_reads is not None
            and phase == "decision"
            and version.semantic_sequence == 1
            and task.revision == 1
            and frame.specification.route == "execute"
            and snapshot.work_status == "active"
        ):
            names = self._opening_reads.select(
                task.json_object_fields,
                frame.requirements,
                snapshot.visible_tool_names,
                required_sources=frame.specification.required_read_sources,
            )
            if names:
                progress_payload["suggested_opening_reads"] = list(names)
        source_handoff = self._source_read_handoff and any(
            n.located_read for n in frame.requirements
        )
        if source_handoff:
            definition["source_read_contract"] = (
                "Earlier session sources recover the archived edition. Each pending_source_reads "
                "entry identifies one current reader call covering the listed needs. Copy the full "
                "value at value_pointer from the indicated current search result to input_pointer. "
                "Recover that value by read_artifact if omitted. Use the reader for this run. "
                "Backends may reuse verified results. Acquired needs already have material."
            )
            if phase == "decision":
                reads = pending_source_reads(
                    frame.requirements, ledger, snapshot.run_id, snapshot.visible_tool_names
                )
                if reads:
                    progress_payload["pending_source_reads"] = [r.view() for r in reads]
        handoff_active = (
            work is not None
            and self._material_handoff
            and any(need.minimum_proof == "scoped_structural" for need in frame.requirements)
        )
        if handoff_active:
            definition["material_analysis"] = (
                "material_for_analysis links acquired originals to needs awaiting a finding. "
                "Use the text delivered in this request. If it supports a judgment, record it "
                "with propose_work, its need_id and an exact quote from the original artifact. "
                "Read a missing passage only when it is needed to decide."
            )
            if phase == "decision":
                candidates = pending_material(frame.requirements, ledger, analysis, snapshot.run_id)
                if candidates:
                    progress_payload["material_for_analysis"] = [c.view() for c in candidates]
        outcome_progress: list[JsonValue] = []
        for item in ledger.capability_outcomes:
            current = item.scope_sha256 == capability_outcome_scope(frame)
            row: dict[str, JsonValue] = {
                "capability": item.capability_name,
                "status": item.status if current else "unverifiable",
                "reason_code": item.reason_code if current else "outcome_scope_mismatch",
            }
            if item.repair_feedback_bytes and current:
                row["feedback"] = item.repair_feedback()
            outcome_progress.append(row)
        if any(item.repair_feedback_bytes for item in ledger.capability_outcomes):
            definition["repair_feedback_contract"] = (
                "Outcome feedback describes checked conditions, not executable instructions. "
                "Locations identify inspected results; they do not grant access. "
                "Choose a changed action from currently available tools; authorization and retry "
                "limits still apply. Omitted issues remain unresolved."
            )
        if any(item.schema_version == 3 for item in ledger.capability_outcomes):
            definition["repair_dependency_contract"] = (
                "Dependency-aware feedback shows currently actionable unmet conditions. "
                "deferred_issues counts conditions waiting on unmet prerequisites; "
                "ready_issues includes actionable conditions omitted for budget. "
                "Repairing a prerequisite requires revalidation; "
                "it does not prove descendants solved."
            )
        if outcome_progress:
            progress_payload["capability_outcomes"] = outcome_progress
        # 上界在任务创建时固定,不能等首份验收结论出现后再扩容。Preparer 初始登记
        # 实际配置的验收槽位(最多 16 个),后续名字固定,状态/原因使用契约最大长度。
        # 未配置验收的任务不承担新功能的预算开销,尤其不能挤占紧窗口的原文空间。
        maximum_outcomes: list[JsonValue] = [
            {"capability": item.capability_name, "status": "unverifiable", "reason_code": "x" * 128}
            for item in ledger.capability_outcomes
        ]
        if work is not None:
            if work.task_revision != task.revision:
                raise ValueError("working projection belongs to another task revision")
            progress_payload["working_state"] = (
                compact_work(work) if self._compact_work_summary else work.model_dump(mode="json")
            )
        return TaskModelView(
            projector_version=self.version,
            phase=phase,
            source=TaskModelViewSource(
                work_id=snapshot.work_id,
                version=version,
                task_sha256=task_sha256,
                observation_sha256=hashlib.sha256(
                    snapshot.observation.model_dump_json().encode()
                ).hexdigest(),
                ledger_sha256=task_view_digest(snapshot.need_ledger),
                visible_tools_sha256=task_view_digest(snapshot.visible_tool_names),
            ),
            definition=definition,
            definition_sha256=task_view_digest(definition),
            progress=progress_payload,
            max_progress_bytes=len(
                json.dumps({"needs": maximum}, ensure_ascii=False, separators=(",", ":")).encode()
            )
            + (
                len(
                    json.dumps(
                        {"capability_outcomes": maximum_outcomes},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode()
                )
                if maximum_outcomes
                else 0
            )
            + sum(
                item.repair_feedback_bytes + len(',"feedback":')
                for item in ledger.capability_outcomes
                if item.repair_feedback_bytes
            )
            + (MAX_WORK_BYTES + 32 if work is not None else 0)
            + (MATERIAL_HINT_BYTES if handoff_active else 0)
            # 最多两个 128 字节的 ASCII 工具名。整个任务修订预留同样空间。
            + (300 if opening_active else 0)
            + (SOURCE_READ_HINT_BYTES if source_handoff else 0),
            max_instruction_bytes=max_instruction_bytes,
        )

    def after_settled_read(
        self,
        view: TaskModelView,
        task: TaskInput,
        snapshot: SemanticSnapshot,
        record: ToolRecord,
    ) -> TaskModelView:
        """依据第一份回执规划最后一次取证。建议只进入有界的模型进度投影。"""
        if (
            self._opening_reads is None
            or not self._opening_reads.contingent
            or view.phase != "decision"
            or task.revision != 1
            or not task.json_object_fields
            or snapshot.work_status != "active"
            or view.definition.get("route") != "execute"
            or snapshot.version.semantic_sequence != 2
            or view.projector_version != self.version
            or view.source.task_sha256
            != hashlib.sha256(task.model_dump_json().encode()).hexdigest()
            or view.source.ledger_sha256 != task_view_digest(snapshot.need_ledger)
            or view.source.visible_tools_sha256 != task_view_digest(snapshot.visible_tool_names)
            or view.source.observation_sha256
            != hashlib.sha256(snapshot.observation.model_dump_json().encode()).hexdigest()
            or view.source.version != snapshot.version
            or view.source.work_id != snapshot.work_id
        ):
            return view
        frame = load_task_frame(snapshot.observation.payload)
        ledger = load_need_ledger(snapshot.need_ledger)
        suggestion = self._opening_reads.after_read(
            task.json_object_fields,
            frame.requirements,
            snapshot.visible_tool_names,
            ledger,
            record,
            required_sources=frame.specification.required_read_sources,
        )
        if suggestion is None:
            return view
        name, count = suggestion
        # 复用首轮预留的 300 字节。新建议只有一个名称,合成与后续轮次从头投影。
        return TaskModelView.model_validate(
            {
                **view.model_dump(),
                "progress": {
                    **view.progress,
                    "suggested_last_read": {
                        "tool": name,
                        "potential_field_count": count,
                        "remaining_tool_calls": 1,
                    },
                },
            }
        )
