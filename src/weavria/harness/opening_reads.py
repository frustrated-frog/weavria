"""按用户交付字段选择首批只读来源。来源元数据只能估计覆盖,核验仍须真实回执。"""

from collections import Counter
from itertools import combinations

from weavria.core import task_view_digest
from weavria.tools import ToolRegistry

from .requirements import InformationRequirement


class OpeningReadPlanner:
    """冻结可用来源的必填字符串输出,每个来源一次调用。最多精确规划两次读取。"""

    def __init__(self, tools: ToolRegistry, *, max_reads: int) -> None:
        if type(max_reads) is not int or max_reads not in (1, 2):
            raise ValueError("opening read width must be one or two")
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
                sources.append((d.name, d.version, fields))
        self._sources = tuple(sorted(sources))
        self._max_reads = max_reads
        self._version = f"opening-reads/1:{max_reads}:{task_view_digest(self._sources)}"

    @property
    def version(self) -> str:
        return self._version

    def select(
        self,
        fields: tuple[str, ...],
        requirements: tuple[InformationRequirement, ...],
        visible: tuple[str, ...],
    ) -> tuple[str, ...]:
        """在可见工具中最大化字段并集。同分先省调用,再按稳定名称排序。"""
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
            for name in visible_names.intersection(need.capability_names):
                allowed.setdefault(name, set()).update(matched)
        masks: dict[int, str] = {}
        for name, _, promised in self._sources:
            if name in allowed:
                mask = sum(bits[key] for key in promised if key in allowed[name])
                if mask:
                    # 同一覆盖集合只需保留规范名称最早的候选,注册顺序不影响重放。
                    masks.setdefault(mask, name)
        best: tuple[str, ...] = ()
        covered = 0
        for width in range(1, self._max_reads + 1):
            for group in combinations(masks.items(), width):
                combined = 0
                for mask, _ in group:
                    combined |= mask
                count = combined.bit_count()
                names = tuple(sorted(name for _, name in group))
                if count > covered or (
                    count == covered and (len(names), names) < (len(best), best)
                ):
                    best, covered = names, count
        return best
