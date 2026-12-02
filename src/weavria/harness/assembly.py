"""统一装配与请求生命周期;决策、工具执行及持久化仍由 SessionEngine 负责。"""

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import JsonValue

from weavria.artifacts import ArtifactSnapshot
from weavria.context import (
    ContextCompilerConfig,
    HistoryRetrievalConfig,
    ModelRequestContextCompiler,
    ModelRequestContextConfig,
    ModelRequestTokenCounter,
    SessionTokenCounter,
)
from weavria.core import ApplicationObservation, RecoveryLimits, SessionResult, TaskUpdate
from weavria.memory import (
    MemoryAccess,
    MemoryError,
    MemoryScope,
    SQLiteMemoryStore,
    TaskMemoryRetriever,
)
from weavria.models import ModelCallError, ModelProvider, SessionModelProvider
from weavria.runtime import (
    CompletionPolicy,
    ModelReadRetryReviewer,
    ReadRetryScopeResolver,
    RunLimits,
    TaskModelProjector,
    ToolScheduling,
    settle_mutation,
)
from weavria.sessions import (
    HarnessExtensions,
    SessionBusyError,
    SessionEngine,
    SessionForkAccess,
    TaskAccessPolicy,
    TaskContinuationResult,
    TaskRun,
    TaskVersion,
)
from weavria.tools import ToolPolicy, ToolRegistry, context_summary_tool

from .bounded_fact import BoundedFactContract
from .capabilities import CapabilityDiscoveryPolicy, CapabilityResolver
from .capability_discovery import CapabilityDiscoveryReport, ModelCapabilityDiscovery
from .capability_index import HybridCapabilityIndex
from .configuration import HarnessConfig
from .coverage import CapabilityEvidenceProfile, ModelRequirementCoverageValidator
from .located_read import LocatedReadRoute
from .memory_admission import ConservativeMemoryAdmission, MemoryFormationError
from .memory_context import MemoryContextSource
from .memory_features import MemoryReviewFeatureProvider, MemoryReviewFeatures
from .memory_formation import MemoryExtractor, MemoryFormationEngine, MemoryReviewer
from .memory_generation import MemoryGenerationPolicy
from .memory_models import ModelMemoryExtractor, ModelMemoryReviewer
from .memory_query_expansion import ModelMemoryQueryExpander
from .memory_refinement import MemoryRefinementPolicy
from .memory_session import SessionMemoryBinding, SessionMemoryIngestor
from .memory_sufficiency import MemoryEvidenceAssessor
from .opening_reads import OpeningReadPlanner
from .outcomes import CapabilityOutcomeResolver, CapabilityOutcomeVerifier
from .requirements import EvidenceExtractor, EvidenceResolver
from .session import TaskAwareSessionPreparer
from .task_continuation import TaskContinuation
from .task_view import TaskModelViewProjector
from .understanding import ModelTaskInterpreter, TaskUnderstandingEngine
from .work import WorkRechecker, work_tool
from .work_patch import work_patch_tool
from .work_recheck import ModelWorkRechecker
from .working_set import AdaptiveCapabilityPolicy, CapabilityWorkingSetPolicy


@dataclass(frozen=True)
class HarnessEvidence:
    """声明应用证据与发现策略, 由统一入口组装理解、审计和归约。"""

    profiles: tuple[CapabilityEvidenceProfile, ...] = ()
    extractors: tuple[EvidenceExtractor, ...] = ()
    discovery_policy: CapabilityDiscoveryPolicy | None = None
    audit_requirements: bool = False
    outcome_verifiers: tuple[CapabilityOutcomeVerifier, ...] = ()
    bounded_fact: BoundedFactContract | None = None
    located_reads: tuple[LocatedReadRoute, ...] = ()


@dataclass(frozen=True)
class HarnessMemory:
    """一份宿主授权对应一个 Harness;配置提取器和审阅器才启用自动形成。

    只读模式不需要模型。写入模式仍由形成引擎决定哪些候选值得保留,
    不会把所有消息直接当作长期事实。供应商连接由调用者管理。
    """

    path: Path
    access: MemoryAccess
    scope: MemoryScope
    author_subject: str
    extractor: MemoryExtractor | None = None
    reviewer: MemoryReviewer | None = None
    timezone: str = "UTC"
    max_duration: float = 30
    max_events: int = 512
    max_recall_bytes: int = 8192
    admission: ConservativeMemoryAdmission | None = None
    # 显式选择当前已知但生效起点未知的事实;不改变其时间字段或权威等级。
    include_unknown_time: bool = False
    retrieval: TaskMemoryRetriever | None = None
    evidence_assessor: MemoryEvidenceAssessor | None = None
    refinement: MemoryRefinementPolicy | None = None
    query_expander: ModelMemoryQueryExpander | None = None

    @classmethod
    def from_model(
        cls,
        path: Path,
        access: MemoryAccess,
        scope: MemoryScope,
        author_subject: str,
        *,
        model: ModelProvider,
        configuration_id: str,
        profile: Literal["basic", "fact_sets", "conditions"] = "basic",
        generation: MemoryGenerationPolicy | None = None,
        timezone: str = "UTC",
        max_duration: float = 30,
        max_events: int = 512,
        max_recall_bytes: int = 8192,
        include_unknown_time: bool = False,
        retrieval: TaskMemoryRetriever | None = None,
    ) -> Self:
        """一份配置成套构造提取、审阅、准入;增强语义与修复调用均显式选择。"""
        if profile not in {"basic", "fact_sets", "conditions"}:
            raise ValueError("unknown memory formation profile")
        enhanced = profile != "basic"
        # 事实集协议需要结构化生成,但默认不额外支付修复调用。
        policy = generation or (MemoryGenerationPolicy(max_repairs=0) if enhanced else None)
        return cls(
            path,
            access,
            scope,
            author_subject,
            extractor=ModelMemoryExtractor(
                model,
                configuration_id=configuration_id,
                generation=policy,
                claim_modalities=enhanced,
            ),
            reviewer=ModelMemoryReviewer(
                model,
                configuration_id=configuration_id,
                generation=policy,
                family_alignment=enhanced,
                set_reconciliation=enhanced,
                semantic_conditions=profile == "conditions",
            ),
            admission=ConservativeMemoryAdmission(
                set_reconciliation=enhanced, semantic_conditions=profile == "conditions"
            ),
            timezone=timezone,
            max_duration=max_duration,
            max_events=max_events,
            max_recall_bytes=max_recall_bytes,
            include_unknown_time=include_unknown_time,
            retrieval=retrieval,
        )

    def __post_init__(self) -> None:
        if type(self.include_unknown_time) is not bool:
            raise ValueError("include_unknown_time must be a boolean")
        if (self.extractor is None) != (self.reviewer is None):
            raise ValueError("memory formation requires both extractor and reviewer")
        if self.admission is not None and self.reviewer is None:
            raise ValueError("memory admission requires formation components")
        required = (
            self.reviewer.features
            if isinstance(self.reviewer, MemoryReviewFeatureProvider)
            else MemoryReviewFeatures()
        )
        admission = self.admission or ConservativeMemoryAdmission()
        if not admission.features.supports(required):
            raise ValueError("memory reviewer features are not supported by admission")
        if self.reviewer is not None:
            object.__setattr__(self, "admission", admission)
        if self.scope not in self.access.readable_scopes:
            raise ValueError("Harness memory requires explicit read access")
        if self.extractor is not None and self.scope not in self.access.writable_scopes:
            raise ValueError("memory formation requires explicit write access")
        if (
            isinstance(self.max_duration, bool)
            or not math.isfinite(self.max_duration)
            or not 0 < self.max_duration <= 3600
        ):
            raise ValueError("memory duration must be in (0, 3600]")
        if type(self.max_events) is not int or not 1 <= self.max_events <= 10000:
            raise ValueError("memory event budget must be in [1, 10000]")
        if type(self.max_recall_bytes) is not int or not 1 <= self.max_recall_bytes <= 262144:
            raise ValueError("memory recall byte budget must be in [1, 262144]")
        SessionMemoryBinding("validation", self.scope, self.author_subject, self.timezone)
        # Pydantic 值包含嵌套结构;装配时复制授权,避免调用者后续修改影响运行。
        object.__setattr__(
            self, "access", MemoryAccess.model_validate_json(self.access.model_dump_json())
        )
        object.__setattr__(
            self, "scope", MemoryScope.model_validate_json(self.scope.model_dump_json())
        )


@dataclass(frozen=True)
class MemoryUpdateReport:
    """请求后处理结果,与已经提交的 Runtime 终态相互独立。"""

    status: Literal["disabled", "read_only", "completed", "deferred", "failed"]
    through_sequence: int = 0
    cursor: int = 0
    processed_events: int = 0
    error_type: str | None = None
    # 本次调用确认处理的候选,并非库中事实总数或新写入条数。重试可能为零。
    extracted_candidates: int = 0
    admitted_candidates: int = 0
    rejected_candidates: int = 0
    deferred_candidates: int = 0


@dataclass(frozen=True)
class HarnessResult:
    session: SessionResult
    memory: MemoryUpdateReport
    prior_memory: MemoryUpdateReport


class AgentHarness:
    """装配上下文、任务理解与记忆,拥有 Session/Memory 存储和所有请求的生命周期。

    不创建第二个执行循环。任务理解可选:不配置时直接进入 AgentLoop。
    同一会话的串行区间覆盖记忆形成,避免下一输入与上一次形成并发。
    不同会话可并发;同作用域冲突交给 MemoryFormationEngine 的版本重审处理。
    """

    @classmethod
    def from_config(
        cls,
        path: Path,
        *,
        config: HarnessConfig,
        model: SessionModelProvider,
        tools: ToolRegistry,
        token_counter: SessionTokenCounter,
        reasoning_model: ModelProvider | None = None,
        reasoning_counter: ModelRequestTokenCounter | None = None,
        evidence: HarnessEvidence | None = None,
        preparation_context: ModelRequestContextConfig | None = None,
        discovery_reporter: Callable[[CapabilityDiscoveryReport], Awaitable[None]] | None = None,
        capability_index: HybridCapabilityIndex | None = None,
        task_model_projector: TaskModelProjector | None = None,
        configuration_metadata: dict[str, JsonValue] | None = None,
        extensions: HarnessExtensions | None = None,
        memory: HarnessMemory | None = None,
        memory_model: ModelProvider | None = None,
        instructions: str = "",
        completion: CompletionPolicy | None = None,
        policy: ToolPolicy | None = None,
        scheduling: ToolScheduling | None = None,
        read_retry_scope_resolver: ReadRetryScopeResolver | None = None,
        read_retry_reviewer: ModelReadRetryReviewer | None = None,
    ) -> Self:
        """按同一配置装配已有组件;应用无需构造理解器、记忆形成或恢复链路。

        reasoning_model 供任务理解使用,也是未单独指定 memory_model 时的形成
        模型。模型连接和匹配的计量器由宿主提供,框架不猜测供应商或认证信息。
        evidence 声明应用证据和发现约束; 审计复用理解模型及其独立预算。
        capability_index 可缩小语义发现的检查范围;宿主先打开其编码器,
        并在 Harness 关闭后再关闭编码器。仅开启 semantic_discovery 时可注入。
        """
        understanding = None
        work_rechecker = None
        if (
            discovery_reporter is not None or capability_index is not None
        ) and config.semantic_discovery is None:
            raise ValueError("discovery reporter and index require semantic discovery")
        if not config.task_understanding and (
            evidence is not None or preparation_context is not None
        ):
            raise ValueError("evidence and preparation context require task understanding")
        if task_model_projector is not None and (
            config.plan_opening_reads or config.contingent_opening_reads
        ):
            raise ValueError("custom task projectors must configure their own opening reads")
        if task_model_projector is not None and not (
            config.task_understanding and config.project_task_view
        ):
            raise ValueError("custom task projector requires an enabled task view")
        if config.task_understanding:
            if reasoning_model is None or reasoning_counter is None:
                raise ValueError("task understanding requires reasoning model and counter")
            if not reasoning_model.capabilities.tool_calls:
                raise ValueError("task understanding requires structured tool-call capability")
            # 显式采用调用方提供的窗口作为两种模型角色的共同允许窗口。
            # 准备角色输出上限用自己的计量器,不会复制执行模型的输出额度。
            preparation_context = preparation_context or ModelRequestContextConfig(
                window_tokens=config.context.window_tokens,
                output_tokens=reasoning_counter.output_tokens,
                safety_tokens=config.context.safety_tokens,
                max_request_bytes=config.limits.max_request_bytes,
                max_history_bytes=min(8000, config.limits.max_request_bytes),
            )
            compiler = ModelRequestContextCompiler(
                counter=reasoning_counter,
                config=preparation_context,
            )
            interpreter = ModelTaskInterpreter(
                reasoning_model,
                context_compiler=compiler,
                compact_field_declarations=config.compact_field_declarations,
            )
            if config.work_recheck:
                work_rechecker = ModelWorkRechecker(
                    reasoning_model,
                    context_compiler=compiler,
                    configuration_id=config.configuration_id,
                )
            audit = evidence is not None and evidence.audit_requirements
            understanding = TaskUnderstandingEngine(
                interpreter,
                coverage_validator=(
                    ModelRequirementCoverageValidator(reasoning_model, context_compiler=compiler)
                    if audit
                    else None
                ),
                coverage_repairer=interpreter if audit else None,
                evidence_profiles=evidence.profiles if evidence is not None else (),
                located_reads=evidence.located_reads if evidence is not None else (),
                max_duration=config.preparation_max_duration,
                discovery=ModelCapabilityDiscovery(
                    reasoning_model,
                    context_compiler=compiler,
                    configuration_id=config.configuration_id,
                    config=config.semantic_discovery,
                    on_report=discovery_reporter,
                    candidate_index=capability_index,
                )
                if config.semantic_discovery is not None
                else None,
            )
        if memory is not None and (memory.extractor is not None or memory.admission is not None):
            raise ValueError(
                "from_config memory must supply storage and scope, not formation components"
            )
        if config.memory_write != "off":
            formation_model = memory_model if memory_model is not None else reasoning_model
            if memory is None or formation_model is None:
                raise ValueError("memory write requires storage, scope and a formation model")
            if not formation_model.capabilities.tool_calls:
                raise ValueError("memory formation requires structured tool-call capability")
            memory = HarnessMemory.from_model(
                memory.path,
                memory.access,
                memory.scope,
                memory.author_subject,
                model=formation_model,
                configuration_id=config.configuration_id,
                profile=config.memory_write,
                timezone=memory.timezone,
                max_duration=memory.max_duration,
                max_events=memory.max_events,
                max_recall_bytes=memory.max_recall_bytes,
                include_unknown_time=memory.include_unknown_time,
                retrieval=memory.retrieval,
            )
        opening_reads = None
        if config.plan_opening_reads or config.contingent_opening_reads:
            # 分两轮读至少占用两次探索决策。必须保留合成机会,否则仍推荐整批。
            limits = config.limits
            exploration_calls = limits.max_model_calls - max(1, limits.finalization_model_calls)
            opening_reads = OpeningReadPlanner(
                tools,
                max_reads=min(2, limits.max_tool_calls),
                contingent=config.contingent_opening_reads
                and limits.max_tool_calls == 2
                and exploration_calls >= 2,
            )
        return cls(
            path,
            model=model,
            tools=tools,
            context=config.context,
            token_counter=token_counter,
            instructions=instructions,
            limits=config.limits,
            max_request_duration=config.max_request_duration,
            memory_catchup_fraction=config.memory_catchup_fraction,
            understanding=understanding,
            evidence_extractors=evidence.extractors if evidence is not None else (),
            outcome_verifiers=evidence.outcome_verifiers if evidence is not None else (),
            bounded_fact=evidence.bounded_fact if evidence is not None else None,
            discovery_policy=evidence.discovery_policy if evidence is not None else None,
            read_retry_experience=config.read_retry_experience,
            read_retry_feedback=config.read_retry_feedback,
            read_retry_scope_resolver=read_retry_scope_resolver,
            read_retry_reviewer=read_retry_reviewer,
            working_records=config.working_records,
            work_updates=config.work_updates,
            work_material_handoff=config.work_material_handoff,
            source_read_handoff=config.source_read_handoff,
            work_rechecker=work_rechecker,
            adaptive_capabilities=config.adaptive_capabilities,
            memory=memory,
            history_retrieval=HistoryRetrievalConfig() if config.history_retrieval else None,
            context_recovery=(
                config.recovery_limits or RecoveryLimits(schema_version=2, retention="chain")
            )
            if config.context_recovery
            else None,
            task_model_projector=(
                task_model_projector
                or TaskModelViewProjector(
                    compact_work_summary=config.context.work_summary_compaction,
                    material_handoff=config.work_material_handoff,
                    source_read_handoff=config.source_read_handoff,
                    opening_reads=opening_reads,
                )
                if config.task_understanding and config.project_task_view
                else None
            ),
            completion=completion,
            policy=policy,
            scheduling=scheduling,
            configuration_id=config.configuration_id,
            extensions=extensions,
            configuration_metadata=configuration_metadata,
        )

    def __init__(
        self,
        path: Path,
        *,
        model: SessionModelProvider,
        tools: ToolRegistry,
        context: ContextCompilerConfig,
        token_counter: SessionTokenCounter,
        instructions: str = "",
        limits: RunLimits | None = None,
        max_request_duration: float | None = None,
        memory_catchup_fraction: float = 0.1,
        completion: CompletionPolicy | None = None,
        understanding: TaskUnderstandingEngine | None = None,
        evidence_extractors: tuple[EvidenceExtractor, ...] = (),
        outcome_verifiers: tuple[CapabilityOutcomeVerifier, ...] = (),
        bounded_fact: BoundedFactContract | None = None,
        discovery_policy: CapabilityDiscoveryPolicy | None = None,
        read_retry_experience: bool = False,
        read_retry_feedback: bool = True,
        working_records: bool = False,
        work_updates: Literal["replace", "patch"] = "replace",
        work_material_handoff: bool = False,
        source_read_handoff: bool = False,
        work_rechecker: WorkRechecker | None = None,
        working_set: CapabilityWorkingSetPolicy | None = None,
        adaptive_capabilities: bool = True,
        memory: HarnessMemory | None = None,
        history_retrieval: HistoryRetrievalConfig | None = None,
        context_recovery: RecoveryLimits | None = None,
        task_model_projector: TaskModelProjector | None = None,
        policy: ToolPolicy | None = None,
        scheduling: ToolScheduling | None = None,
        read_retry_scope_resolver: ReadRetryScopeResolver | None = None,
        read_retry_reviewer: ModelReadRetryReviewer | None = None,
        configuration_id: str | None = None,
        configuration_metadata: dict[str, JsonValue] | None = None,
        extensions: HarnessExtensions | None = None,
    ) -> None:
        if context.semantic_compaction and context_recovery is None:
            raise ValueError("semantic compaction requires context recovery")
        if bounded_fact is not None:
            read_tools = {t.name for t in tools.descriptors if t.behavior == "read_only"}
            if understanding is None or not bounded_fact.source_tools <= read_tools:
                raise ValueError(
                    "bounded fact requires task understanding and registered read-only sources"
                )
        if outcome_verifiers and (understanding is None or not adaptive_capabilities):
            raise ValueError("outcome verifiers require understanding and adaptive capabilities")
        if working_records and understanding is None:
            raise ValueError("working records require task understanding")
        if work_material_handoff and not working_records:
            raise ValueError("material handoff requires working records")
        if work_rechecker is not None and not working_records:
            raise ValueError("work rechecker requires working records")
        if work_updates not in {"replace", "patch"}:
            raise ValueError("unknown work update mode")
        if work_updates == "patch" and not working_records:
            raise ValueError("work patches require working records")
        if working_records:
            for component in (working_set, task_model_projector):
                if (
                    component is not None
                    and getattr(component, "working_records_version", None) != 1
                ):
                    raise ValueError(
                        "custom work selection/projection must support working records v1"
                    )
        if source_read_handoff and understanding is None:
            raise ValueError("source read handoff requires task understanding")
        if (working_records or source_read_handoff) and task_model_projector is None:
            task_model_projector = TaskModelViewProjector(
                compact_work_summary=context.work_summary_compaction,
                material_handoff=work_material_handoff,
                source_read_handoff=source_read_handoff,
            )
        if working_set is not None and not adaptive_capabilities:
            raise ValueError("a custom working set requires adaptive capabilities")
        if working_set is not None and understanding is None:
            raise ValueError("capability working set requires task understanding")
        duration = (
            (limits or RunLimits()).max_duration
            if max_request_duration is None
            else max_request_duration
        )
        if isinstance(duration, bool) or not math.isfinite(duration) or duration <= 0:
            raise ValueError("Harness request duration must be positive and finite")
        if (
            isinstance(memory_catchup_fraction, bool)
            or not math.isfinite(memory_catchup_fraction)
            or not 0 <= memory_catchup_fraction < 1
        ):
            raise ValueError("memory catchup fraction must be in [0, 1)")
        self._max_request_duration = duration
        self._memory_catchup_fraction = memory_catchup_fraction
        self._memory = memory
        self._memory_store = SQLiteMemoryStore(memory.path) if memory else None
        source = (
            MemoryContextSource(
                self._memory_store,
                access=memory.access,
                scope=memory.scope,
                max_bytes=memory.max_recall_bytes,
                include_unknown_time=memory.include_unknown_time,
                retriever=memory.retrieval,
                evidence=memory.evidence_assessor,
                refinement=memory.refinement,
                query_expander=memory.query_expander,
            )
            if memory is not None and self._memory_store is not None
            else None
        )
        self.sessions = SessionEngine(
            path,
            read_retry_experience=read_retry_experience,
            read_retry_feedback=read_retry_feedback,
            read_retry_scope_resolver=read_retry_scope_resolver,
            read_retry_reviewer=read_retry_reviewer,
            model=model,
            tools=tools,
            instructions=instructions,
            limits=limits,
            max_request_duration=duration,
            completion=completion,
            context_compiler=context,
            token_counter=token_counter,
            task_preparation=TaskAwareSessionPreparer(
                understanding,
                bounded_fact=bounded_fact,
                evidence=EvidenceResolver(evidence_extractors) if evidence_extractors else None,
                capabilities=CapabilityResolver(policy=discovery_policy)
                if discovery_policy
                else None,
                working_set=(working_set or AdaptiveCapabilityPolicy())
                if adaptive_capabilities
                else None,
                working_records=working_records,
                work_recheck=work_rechecker is not None,
                material_handoff=work_material_handoff,
                source_read_handoff=source_read_handoff,
                outcomes=CapabilityOutcomeResolver(outcome_verifiers)
                if outcome_verifiers
                else None,
            )
            if understanding
            else None,
            context_source=source,
            support_tools=(
                *(
                    (
                        (work_patch_tool if work_updates == "patch" else work_tool)(
                            rechecker=work_rechecker
                        ),
                    )
                    if working_records
                    else ()
                ),
                *((context_summary_tool(),) if context.semantic_compaction else ()),
            ),
            history_retrieval=history_retrieval,
            context_recovery=context_recovery,
            task_model_projector=task_model_projector,
            policy=policy,
            scheduling=scheduling,
            extensions=extensions,
            configuration_metadata=configuration_metadata
            if configuration_metadata is not None
            else {
                "harness_version": "unified-harness/9",
                "configuration_id": configuration_id,
                "working_records": working_records,
                "work_updates": work_updates,
                **({"work_material_handoff": True} if work_material_handoff else {}),
                **({"source_read_handoff": True} if source_read_handoff else {}),
                "work_recheck_version": work_rechecker.version if work_rechecker else None,
                "harness_max_request_duration": duration,
                "memory_catchup_fraction": memory_catchup_fraction,
                "memory_admission_version": memory.admission.version
                if memory and memory.admission
                else None,
                "memory_update_max_duration": memory.max_duration if memory else None,
                "memory_update_max_events": memory.max_events if memory else None,
                "memory_include_unknown_time": memory.include_unknown_time if memory else False,
                "memory_formation_version": (
                    f"{memory.extractor.version};{memory.reviewer.version}"
                    if memory and memory.extractor and memory.reviewer
                    else "disabled"
                ),
            },
        )
        self._task_continuation = TaskContinuation(self.sessions, tools, policy)
        self._ingestor = (
            SessionMemoryIngestor(
                self.sessions.store,
                MemoryFormationEngine(
                    self._memory_store,
                    memory.extractor,
                    memory.reviewer,
                    admission=memory.admission,
                ),
            )
            if memory and self._memory_store and memory.extractor and memory.reviewer
            else None
        )
        self._active: dict[str, asyncio.Task[object]] = {}
        self._opened = False
        self._closing = False
        self._close_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> Self:
        try:
            if self._memory_store is not None:
                await self._memory_store.open()
            await self.sessions.__aenter__()
            self._opened = True
            return self
        except BaseException:
            await self.close()
            raise

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def create(self, session_id: str | None = None) -> str:
        self._require_open()
        return await self.sessions.create(session_id)

    async def fork(
        self,
        source_session_id: str,
        through_run_id: str,
        *,
        session_id: str,
        access: SessionForkAccess,
    ) -> str:
        """从已完成轮次分叉对话, 由宿主授权源会话读取与目标会话写入。"""
        self._require_open()
        return await self.sessions.fork(
            source_session_id, through_run_id, session_id=session_id, access=access
        )

    def _require_open(self) -> None:
        if not self._opened or self._closing:
            raise RuntimeError("Harness is not open")

    def _claim(self, session_id: str) -> None:
        self._require_open()
        owner = asyncio.current_task()
        if owner is None or owner in self._active.values():
            raise RuntimeError("Harness operations require a non-reentrant owned task")
        if session_id in self._active:
            raise SessionBusyError("session is running or forming memory")
        self._active[session_id] = owner

    async def send(
        self,
        session_id: str,
        text: str,
        *,
        input_id: str | None = None,
        application_context: tuple[ApplicationObservation, ...] = (),
        json_object_fields: tuple[str, ...] = (),
        clarification_id: str | None = None,
    ) -> HarnessResult:
        """共享父期限执行与形成;重复 input_id 不重跑模型,可续接形成。

        Session 阶段被父期限取消可抛 TimeoutError;已提交结果后的形成超时
        返回 deferred。外部取消始终传播,事务清理完成后才归还请求所有权。
        """
        self._claim(session_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._max_request_duration
        try:
            # 前置追赶最多占父预算的一小部分,不能先耗尽回答时间。
            prior_memory = await self._update_memory(
                session_id,
                deadline=min(
                    deadline,
                    loop.time() + self._max_request_duration * self._memory_catchup_fraction,
                ),
            )
            # Session 收到剩余期限,其内部探索/收尾继续共享既有 RootBudget。
            # 外层还约束接受输入等存储 I/O;取消时仍等待事务确定,不承诺硬实时。
            async with asyncio.timeout_at(deadline):
                result = await self.sessions.send(
                    session_id,
                    text,
                    input_id=input_id,
                    application_context=application_context,
                    json_object_fields=json_object_fields,
                    clarification_id=clarification_id,
                    max_duration=max(0.000001, deadline - loop.time()),
                )
            return HarnessResult(
                result, await self._update_memory(session_id, deadline=deadline), prior_memory
            )
        finally:
            self._active.pop(session_id, None)

    async def register_task(
        self, task_id: str, session_id: str, run_id: str, *, access: TaskAccessPolicy
    ) -> TaskVersion:
        """将已持久化的 Run 发布为可显式接续的任务。"""
        self._require_open()
        return await self._task_continuation.register(
            task_id, TaskRun(session_id=session_id, run_id=run_id), access
        )

    async def continue_task(
        self,
        task_id: str,
        session_id: str,
        *,
        expected_version: int,
        access: TaskAccessPolicy,
        evidence_reconciliation: bool = False,
    ) -> TaskContinuationResult:
        """在目标会话新建 Run, 用任务版本防止陈旧进度覆盖。"""
        self._claim(session_id)
        try:
            async with asyncio.timeout(self._max_request_duration):
                return await self._task_continuation.advance(
                    task_id,
                    session_id,
                    expected_version,
                    access,
                    evidence_reconciliation=evidence_reconciliation,
                )
        finally:
            self._active.pop(session_id, None)

    async def read_task_artifact(
        self,
        task_id: str,
        session_id: str,
        source_run_id: str,
        artifact_id: str,
        *,
        access: TaskAccessPolicy,
    ) -> ArtifactSnapshot:
        """通过任务来源链及当前授权读取已接受的原始结果。"""
        self._require_open()
        return await self._task_continuation.read_artifact(
            task_id, session_id, source_run_id, artifact_id, access
        )

    async def resume(self, session_id: str, run_id: str) -> HarnessResult:
        """显式恢复 Run, 在同一会话所有权内消费本次接受的记忆事件。"""
        self._claim(session_id)
        try:
            result = await self.sessions.resume(session_id, run_id)
            return HarnessResult(
                result,
                await self._update_memory(session_id),
                MemoryUpdateReport("deferred"),
            )
        finally:
            self._active.pop(session_id, None)

    async def steer(
        self,
        session_id: str,
        text: str,
        *,
        input_id: str | None = None,
        expected_run_id: str | None = None,
    ) -> TaskUpdate:
        self._require_open()
        return await self.sessions.steer(
            session_id,
            text,
            input_id=input_id,
            expected_run_id=expected_run_id,
        )

    async def flush_memory(self, session_id: str) -> MemoryUpdateReport:
        """续接中断或超预算的形成,不创建 Run,不重复执行工具。"""
        self._claim(session_id)
        try:
            return await self._update_memory(session_id)
        finally:
            self._active.pop(session_id, None)

    async def _update_memory(
        self, session_id: str, *, deadline: float | None = None
    ) -> MemoryUpdateReport:
        config, store, ingestor = self._memory, self._memory_store, self._ingestor
        if config is None or store is None:
            return MemoryUpdateReport("disabled")
        if ingestor is None:
            return MemoryUpdateReport("read_only")
        cursor = processed = target = 0
        extracted = admitted = rejected = deferred = 0

        def report(
            status: Literal["completed", "deferred", "failed"], error_type: str | None = None
        ) -> MemoryUpdateReport:
            return MemoryUpdateReport(
                status,
                target,
                cursor,
                processed,
                error_type,
                extracted,
                admitted,
                rejected,
                deferred,
            )

        loop = asyncio.get_running_loop()
        end = loop.time() + config.max_duration
        if deadline is not None:
            end = min(end, deadline)
        if end <= loop.time():
            return MemoryUpdateReport("deferred", error_type="RequestBudgetExhausted")
        try:
            async with asyncio.timeout_at(end):
                # 固定本轮消费上界;不能因并发的新事件而无界追赶。
                target, _ = await self.sessions.store.head(session_id)
                cursor = await store.cursor(config.access, config.scope, f"session:{session_id}")
                binding = SessionMemoryBinding(
                    session_id,
                    config.scope,
                    config.author_subject,
                    config.timezone,
                )
                while cursor < target and processed < config.max_events:
                    job = await ingestor.ingest_next(
                        config.access,
                        binding,
                        max_duration=max(0.000001, end - loop.time()),
                    )
                    if job is None:
                        break
                    cursor = job.input.position
                    processed += 1
                    if job.extraction is not None:
                        extracted += len(job.extraction.candidates)
                    if job.plan is not None:
                        admitted += sum(a.status == "admitted" for a in job.plan.admissions)
                        rejected += sum(a.status == "rejected" for a in job.plan.admissions)
                        deferred += sum(a.status == "deferred" for a in job.plan.admissions)
                return report("completed" if cursor >= target else "deferred")
        except TimeoutError:
            # 事务可能已经提交但调用者未观察到;报告 cursor 是确认的下界。
            # 下一次以数据库游标为准,不能盲目重新提取。取消不进入此分支。
            return report("deferred", "TimeoutError")
        except (MemoryError, MemoryFormationError, ModelCallError) as exc:
            return report("failed", type(exc).__name__)

    async def close(self) -> None:
        if asyncio.current_task() in self._active.values():
            raise RuntimeError("an active request cannot close its own Harness")
        self._closing = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_owned())
        _, cancelled = await settle_mutation(asyncio.shield(self._close_task))
        if cancelled:
            raise asyncio.CancelledError

    async def _close_owned(self) -> None:
        # 先等待父请求及其形成调用退出,再关闭二者共同使用的存储。
        active = tuple(self._active.values())
        for task in active:
            task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        try:
            await self.sessions.close()
        finally:
            if self._memory_store is not None:
                await self._memory_store.close()
