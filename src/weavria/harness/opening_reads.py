"""按用户交付字段选择首批只读来源。来源元数据只能估计覆盖,核验仍须真实回执。"""

from collections import Counter
from itertools import combinations

from weavria.core import ErrorCategory, ToolFailedObservation, ToolRecord, task_view_digest
from weavria.tools import ToolRegistry

from .requirements import InformationRequirement, NeedLedger, read_contributed_fields


class OpeningReadPlanner:
    """冻结可用来源的必填字符串输出,每个来源一次调用。最多精确规划两次读取。"""

    def __init__(self, tools: ToolRegistry, *, max_reads: int, contingent: bool = False) -> None:
        if type(max_reads) is not int or max_reads not in (1, 2):
            raise ValueError("opening read width must be one or two")
        if type(contingent) is not bool or (contingent and max_reads != 2):
            raise ValueError("contingent opening reads require a two-read budget")
        self._contingent = contingent
        self._groups: dict[str, str | None] = {}
        self._versions: dict[str, str] = {}
        sources: list[tuple[str, str, tuple[str, ...]]] = []
        for d in tools.descriptors:
            if (
                d.behavior != "read_only"
                or d.risk != "low"
                or d.approval_required
                or d.poll_interval_seconds is not None
                or len(d.name) > 128
                or d.input_schema.get("type") != "object"
                or d.input_schema.get("properties") != {}
                or d.input_schema.get("required")
                or d.output_schema.get("type") != "object"
            ):
                continue
            props, required = d.output_schema.get("properties"), d.output_schema.get("required")
            if not isinstance(props, dict) or not isinstance(required, list):
                continue
            fields = tuple(
                sorted(
                    {
                        key
                        for key in required
                        if isinstance(key, str)
                        and isinstance(prop := props.get(key), dict)
                        and prop.get("type") == "string"
                    }
                )
            )
            if fields:
                self._groups[d.name] = d.source_group
                self._versions[d.name] = d.version
                sources.append((d.name, d.version, fields))
        self._sources = tuple(sorted(sources))
        self._max_reads = max_reads
        self._version = f"opening-reads/1:{max_reads}:{task_view_digest(self._sources)}"

        if contingent:
            self._version += "+contingent/1:" + task_view_digest(self._groups)

    @property
    def contingent(self) -> bool:
        return self._contingent

    @property
    def version(self) -> str:
        return self._version

    def select(
        self,
        fields: tuple[str, ...],
        requirements: tuple[InformationRequirement, ...],
        visible: tuple[str, ...],
        *,
        required_sources: frozenset[str] = frozenset(),
    ) -> tuple[str, ...]:
        """在可见工具中最大化字段并集。同分先省调用,再按稳定名称排序。"""
        coverage = self._coverage(fields, requirements, visible)
        # 等覆盖来源在正常批次内只占一个候选。保留原表供失败分支寻找替代项。
        # 有来源义务时,相同覆盖的必查与替代来源不能合并。无法覆盖全部
        # 必查来源时不发布暗示可满足该义务的首批建议。
        if not required_sources.issubset(coverage) or len(required_sources) > self._max_reads:
            return ()
        masks: dict[tuple[int, str | None], str] = {}
        for name, mask in coverage.items():
            masks.setdefault((mask, name if name in required_sources else None), name)
        best: tuple[str, ...] = ()
        covered = 0
        for width in range(1, self._max_reads + 1):
            for names in combinations(masks.values(), width):
                if not required_sources.issubset(names):
                    continue
                combined = 0
                for name in names:
                    combined |= coverage[name]
                count = combined.bit_count()
                if count > covered or (
                    count == covered and (len(names), names) < (len(best), best)
                ):
                    best, covered = names, count
        if self._contingent and len(best) == 2 and not required_sources:
            # 保持原计划在两次成功时的最大覆盖。只比较该对的两个执行顺序:
            # 若首读失败,换源比继续固定第二项至少多覆盖一项,才值得等一轮回执。
            gain, first = min(
                (
                    (self._option_gain(coverage, first, second), first)
                    for first, second in (best, best[::-1])
                ),
                key=lambda item: (-item[0], item[1]),
            )
            if gain > 0:
                return (first,)
        return best

    def _option_gain(self, coverage: dict[str, int], first: str, second: str) -> int:
        local = {n: m.bit_count() for n, m in coverage.items() if n != first}
        gain = max(local.values()) - local[second]
        group = self._groups[first]
        if group is not None:
            independent = [v for n, v in local.items() if self._groups[n] != group]
            baseline = 0 if self._groups[second] == group else local[second]
            gain = max(gain, max(independent, default=0) - baseline)
        return gain

    def after_read(
        self,
        fields: tuple[str, ...],
        requirements: tuple[InformationRequirement, ...],
        visible: tuple[str, ...],
        ledger: NeedLedger,
        record: ToolRecord,
        *,
        required_sources: frozenset[str] = frozenset(),
    ) -> tuple[str, int] | None:
        """仅对已获准的首次独立读取计算替代或互补来源。调用方核对剩余额度。"""
        name = record.exchange.action.tool_name
        auth = record.authorization
        if (
            not self._contingent
            or auth is None
            or not auth.allowed
            or auth.normalized_arguments
            or self._versions.get(name) != auth.tool_version
        ):
            return None
        group = None
        observation = record.exchange.observation
        if isinstance(observation, ToolFailedObservation):
            category = observation.error.category
            if category not in (
                ErrorCategory.SOURCE_UNAVAILABLE,
                ErrorCategory.TOOL_FAILURE,
                ErrorCategory.TIMEOUT,
            ):
                return None
            # 会话层限定当前 Run。此处核对当前需求账本是否已接受同一调用的失败。
            if not any(
                f.call_id == record.exchange.action.call_id
                and f.tool_name == name
                and f.category == category
                and f.retryable == observation.error.retryable
                for state in ledger.states
                for f in state.failures
            ):
                return None
            if category is ErrorCategory.SOURCE_UNAVAILABLE:
                group = self._groups[name]
        elif record.artifact is None or not any(
            p.producer_call_id == record.exchange.action.call_id
            and p.tool_name == name
            and p.artifact_id == record.artifact.artifact_id
            and p.artifact_sha256 == record.artifact.sha256
            and p.status in ("matched", "partial")
            for p in ledger.probes
        ):
            return None
        # 单读失败不会把目录中同名字段当作已取得。成功也只扣除账本已经覆盖的字段。
        eligible = tuple(
            n for n in visible if n != name and (group is None or self._groups.get(n) != group)
        )
        masks = self._coverage(fields, requirements, eligible, ledger)
        if required_sources:
            # 已由其他来源取得同名字段,不能解除指定来源义务。即便增量字段数
            # 为零,只要它仍能核对一个任务字段,最后一次读取也应留给它。
            need_ids = frozenset(
                n.need_id
                for n in requirements
                if n.required
                and n.source == "external"
                and n.required_fields
                and name in n.capability_names
            )
            pending = required_sources - (
                {name} if read_contributed_fields(record, ledger, need_ids) else set()
            )
            if pending:
                if len(pending) != 1:
                    return None
                target = next(iter(pending))
                possible = self._coverage(fields, requirements, eligible)
                return (target, masks.get(target, 0).bit_count()) if target in possible else None
        if not masks:
            return None
        best = min(masks, key=lambda n: (-masks[n].bit_count(), n))
        return best, masks[best].bit_count()

    def _coverage(
        self,
        fields: tuple[str, ...],
        requirements: tuple[InformationRequirement, ...],
        visible: tuple[str, ...],
        ledger: NeedLedger | None = None,
    ) -> dict[str, int]:
        bits = {key: 1 << i for i, key in enumerate(fields)}
        pointers = {"/" + k.replace("~", "~0").replace("/", "~1"): k for k in bits}
        # 两项独立条件同用一个输出名时,扁平键不足以表达如何合并或比较两个值。
        # 将有歧义的键留给模型,避免把其中一个来源算作整个字段的覆盖。
        occurrences = Counter(p for n in requirements if n.required for p in n.required_fields)
        allowed: dict[str, set[str]] = {}
        visible_names = set(visible)
        for need in requirements:
            # 带定位、作用域证明或前置步骤的需求有自己的执行计划。仅为可直接
            # 取证的字段建立边,同名输出但未关联该需求的来源不参与评分。
            if (
                not need.required
                or need.source != "external"
                or need.located_read
                or need.evidence_match_plans
                or need.depends_on
                or need.minimum_proof != "structural"
                or need.freshness == "current"
                or need.completion_mode != "positive_value_required"
            ):
                continue
            matched = {
                pointers[p] for p in need.required_fields if p in pointers and occurrences[p] == 1
            }
            if ledger is not None:
                state = ledger.state_for(need.need_id)
                matched.intersection_update(
                    pointers[p] for p in state.missing_fields if p in pointers
                )
            for name in visible_names.intersection(need.capability_names):
                allowed.setdefault(name, set()).update(matched)
        coverage: dict[str, int] = {}
        for name, _, promised in self._sources:
            if name in allowed:
                mask = sum(bits[key] for key in promised if key in allowed[name])
                if mask:
                    coverage[name] = mask
        return coverage
