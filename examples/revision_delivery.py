"""在同一预算下验收跨轮修订和从头重做。默认仅核对冻结材料。"""

import argparse
import asyncio
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from pydantic import BaseModel, Field

from examples import dependency_migration as migration
from examples import upgrade_review as upgrade
from examples.inventory_atp import has_receipt, read_digest
from examples.inventory_time import clone
from examples.live_memory_formation import Transport
from examples.m1_harness import implementation_identity, load_dataset, load_environment
from examples.snapshot_catalogue_evidence import SnapshotCatalogueEvidence
from weavria.context import ContextCompilerConfig
from weavria.core import ToolRecord
from weavria.harness import HarnessConfig, HarnessEvidence, LocatedReadRoute
from weavria.runtime import RunLimits

SNAPSHOT_ROUTES = tuple(
    LocatedReadRoute(
        locator="search_snapshot",
        locator_version="1",
        query_input="/query",
        candidates_output="/paths",
        reader=name,
        reader_version="1",
        identity_input="/path",
        identity_output="/path",
        material_output="/text",
    )
    for name in ("read_document", "read_document_mirror")
)

MIGRATION_UPDATE = (
    "安装起点不变。目标组合改为 lexical-memory + openai-compatible, "
    "请修订上一版迁移差异, 按原口径和格式交付完整结果。"
)


def migration_reference(revised: bool) -> migration.Delta:
    if not revised:
        return migration.expected()
    # 手工核对同一冻结提交的清单与锁文件。模型只能获得原始材料。
    return migration.Delta(
        added={"snowballstemmer": "3.0.1", "httpx": "0.28.1"},
        removed={
            "numpy": "2.5.4",
            "onnxruntime": "1.31.1",
            "tokenizers": "0.23.3",
            "tiktoken": "0.14.0",
        },
        retained={},
    )


def migration_errors(output: str | None, revised: bool) -> list[str]:
    try:
        actual = migration.Delta.model_validate(
            json.loads(output or "", object_pairs_hook=migration.unique_object)
        )
    except ValueError:
        return ["invalid_report"]
    expected = migration_reference(revised)
    return [k for k in migration.Delta.model_fields if getattr(actual, k) != getattr(expected, k)]


def stable_upgrade(output: str) -> bool:
    actual = upgrade.Report.model_validate(
        json.loads(output, object_pairs_hook=migration.unique_object)
    )
    gold = upgrade.reference(False)
    return (
        actual.ferrite == gold.ferrite
        and actual.linden.version == gold.linden.version
        and actual.linden.compatible == gold.linden.compatible
    )


def stable_migration(output: str) -> bool:
    actual = migration.Delta.model_validate(
        json.loads(output, object_pairs_hook=migration.unique_object)
    )
    gold = migration.expected()
    sections = actual.model_dump()
    # 一个包必须仍在正确分组、版本相同, 且没有同时出现在另一分组中。
    for section, packages in (("added", gold.added), ("removed", gold.removed)):
        for name, version in packages.items():
            if sections[section].get(name) != version or any(
                name in values for key, values in sections.items() if key != section
            ):
                return False
    return True


@dataclass(frozen=True)
class Scenario:
    name: str
    task: upgrade.ReviewTask
    reference: Callable[[bool], BaseModel]
    stable: Callable[[str], bool]


def scenarios() -> tuple[Scenario, ...]:
    documents = migration.documents()
    return (
        Scenario("upgrade", upgrade.UPGRADE_TASK, upgrade.reference, stable_upgrade),
        Scenario(
            "migration",
            upgrade.ReviewTask(
                migration.QUESTION, MIGRATION_UPDATE, lambda _: dict(documents), migration_errors
            ),
            migration_reference,
            stable_migration,
        ),
    )


def edition_scenario() -> Scenario:
    """两份归档沿用原路径。升级清单稳定, 依据原夹具 Q-19 将测试登记换版。"""
    original = upgrade.archive(False)
    release = original["release.txt"] + "\nCompatibility matrix\n" + original["compatibility.csv"]
    register = original["test-register.csv"]
    old = "T-643,L-730,Larch-8,cold-restore,fail"
    if register.count(old) != 1:
        raise ValueError("frozen QA receipt missing from baseline register")
    updated = register.replace(old, "T-697,L-730,Larch-8,cold-restore,pass")

    def documents(revised: bool) -> dict[str, str]:
        return {"release.txt": release, "test-register.csv": updated if revised else register}

    def check(revised: bool) -> Callable[[tuple[ToolRecord, ...]], list[str]]:
        expected = {name: read_digest(name, text) for name, text in documents(revised).items()}

        def missing(records: tuple[ToolRecord, ...]) -> list[str]:
            return [
                f"missing_current_edition:{name}"
                for name, digest in expected.items()
                if not any(has_receipt(r, name, digest) for r in records)
            ]

        return missing

    task = upgrade.ReviewTask(
        upgrade.INITIAL + " 归档 release.txt 包含发布与兼容性资料,test-register.csv 包含测试登记。",
        "同名归档已重新发布。请核验本轮两份材料并更新完整升级报告,格式不变。",
        documents,
        upgrade.report_errors,
        check(False),
        check(True),
    )
    return Scenario("editions", task, upgrade.reference, stable_upgrade)


def cold_task(task: upgrade.ReviewTask) -> upgrade.ReviewTask:
    # 冷启动只收到两段用户原话与修订时可见的归档。不给首版答案、证据图或路径提示。
    return upgrade.ReviewTask(
        f"原始请求:\n{task.initial}\n\n用户随后修订了请求:\n{task.update}",
        task.update,
        lambda _: task.documents(True),
        lambda output, _: task.errors(output, True),
        task.source_checker(True),
    )


class Observation(BaseModel):
    usage: dict[str, int] = Field(default_factory=dict)


class Stage(BaseModel):
    status: str
    passed: bool
    output: str | None
    failures: list[str]
    reads: list[str]
    provider: list[Observation]


def stable_result(result: Stage, case: Scenario) -> bool | None:
    if result.status != "completed" or result.output is None:
        return None
    try:
        return case.stable(result.output)
    except ValueError:
        return False


def measure(
    stage: Stage, case: Scenario, initial: Stage | None, *, revised: bool
) -> dict[str, object]:
    usage = [row.usage.get("total_tokens") for row in stage.provider]
    # 按文件内容身份计数。新增或同路径已换版的材料不算旧文重读, 镜像算同一份。
    original = case.task.documents(False)
    current = case.task.documents(revised)
    old_reads: set[str] = set(initial.reads) if initial else set()
    repeats = [
        p for p in stage.reads if p in old_reads and p in original and original[p] == current.get(p)
    ]
    return {
        "status": stage.status,
        "passed": stage.passed,
        "failures": stage.failures,
        "stable_correct": stable_result(stage, case),
        "old_source_reads": repeats if initial is not None else None,
        "calls": len(usage),
        "usage_reported": sum(n is not None for n in usage),
        "total_tokens": None if None in usage else sum(n for n in usage if n is not None),
    }


def write(path: Path, value: object) -> None:
    # 一轮结算后才发布完整记录。进程退出不会留下半个可当作成功读取的 JSON。
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


async def run(args: argparse.Namespace) -> int:
    compare_receipts: bool = args.compare_receipts
    compare_located: bool = args.compare_located
    compare_repair: bool = args.compare_query_repair
    branch = "replanned" if compare_repair else "located" if compare_located else "verified"
    compare_handoff: bool = args.compare_source_reads
    if compare_handoff:
        branch = "handoff"
    paired = compare_receipts or compare_located or compare_repair or compare_handoff
    repair_routes = tuple(
        LocatedReadRoute.model_validate(
            {**route.model_dump(), "schema_version": 2, "repair": "unique_term_after_empty"}
        )
        for route in SNAPSHOT_ROUTES
    )
    case_name = args.case or ("editions" if compare_handoff else None)
    cases = (
        (edition_scenario(),)
        if case_name == "editions"
        else tuple(c for c in scenarios() if case_name is None or case_name == c.name)
    )
    # 两个修订臂共用相同的取证契约和读取器后端, 只改变模型收到的待办与上下文偏好。
    routes_by_arm = {"located": SNAPSHOT_ROUTES, "replanned": repair_routes}
    if compare_repair or compare_handoff:
        routes_by_arm["continuation"] = SNAPSHOT_ROUTES
    if compare_handoff:
        # 首版也需要用定位结果关联随后取得的正文。两臂共用这个首版,
        # 否则同一用户任务可能在复制会话之前就因跨回执的字段无法归属而失败。
        routes_by_arm["initial"] = SNAPSHOT_ROUTES
        routes_by_arm[branch] = SNAPSHOT_ROUTES
    frozen = load_dataset()
    setting, budget = frozen.model, frozen.budgets
    config = HarnessConfig(
        configuration_id="revision-delivery/catalogue-1"
        if args.catalogue_proof
        else "revision-delivery/1",
        context=ContextCompilerConfig(
            window_tokens=setting.window_tokens,
            output_tokens=setting.output_tokens,
            safety_tokens=setting.safety_tokens,
        ),
        limits=RunLimits(
            max_model_calls=budget.max_model_calls,
            max_tool_calls=budget.max_tool_calls,
            max_duration=budget.run_seconds,
            max_request_bytes=setting.max_request_bytes,
        ),
        max_request_duration=budget.request_seconds,
        preparation_max_duration=budget.preparation_seconds,
        working_records=True,
        work_updates="patch",
        work_recheck=True,
    )
    manifest = {
        "version": config.configuration_id,
        "config": asdict(config),
        "model": setting.model_dump(),
        "repeats": args.repeats,
        "audit_requirements": True,
        "catalogue_proof": args.catalogue_proof,
        "compare_receipts": compare_receipts,
        "compare_located": compare_located,
        "compare_query_repair": compare_repair,
        "compare_source_reads": compare_handoff,
        "located_reads_by_stage": {
            arm: [route.model_dump(mode="json") for route in routes]
            for arm, routes in routes_by_arm.items()
            if arm in {"initial", "continuation", branch}
        },
        "transport_timeout": budget.model_seconds,
        "implementation": implementation_identity(),
        "evaluation_sources": {
            p.name: upgrade.sha(p.read_text())
            for p in (
                Path(__file__),
                Path(upgrade.__file__),
                Path(migration.__file__),
                Path(__file__).with_name("live_memory_formation.py"),
                Path(__file__).with_name("snapshot_catalogue_evidence.py"),
                Path(__file__).with_name("inventory_atp.py"),
            )
        },
        "cases": {
            case.name: {
                "questions": [
                    upgrade.sha(s)
                    for s in (case.task.initial, case.task.update, cold_task(case.task).initial)
                ],
                "documents": [
                    {p: upgrade.sha(s) for p, s in case.task.documents(revised).items()}
                    for revised in (False, True)
                ],
                "references": [
                    upgrade.sha(case.reference(revised).model_dump_json())
                    for revised in (False, True)
                ],
            }
            for case in cases
        },
    }
    if not args.live:
        print(json.dumps(manifest["cases"], ensure_ascii=False, indent=2))
        return 0
    load_environment(args.env_file)
    base = os.environ.get("WEAVRIA_MODEL_BASE_URL", "").rstrip("/")
    key = os.environ.get("WEAVRIA_MODEL_API_KEY")
    if (
        base != "https://api.openai.com/v1"
        or os.environ.get("WEAVRIA_MODEL_NAME") != setting.name
        or not key
    ):
        raise ValueError("需要与冻结 M1 配置匹配的模型、端点与凭据")
    out: Path = args.out
    await asyncio.to_thread(out.mkdir, exist_ok=False, parents=True)
    write(out / "manifest.json", manifest)
    model = setting.provider_config()
    transport = Transport(base, key, budget.model_seconds)
    summary: list[dict[str, object]] = []
    try:
        for n in range(1, args.repeats + 1):
            for i, case in enumerate(cases):
                folder = out / f"{case.name}-{n}"
                folder.mkdir()
                initial: Stage | None = None
                metrics: dict[str, dict[str, object]] = {}
                # 每对共用一个实际首版, 交替安排冷重做和续接的先后以减少顺序偏差。
                middle: tuple[str, ...] = (
                    ("continuation", "cold") if (n + i) % 2 else ("cold", "continuation")
                )
                if paired:
                    middle = tuple(branch if arm == "cold" else arm for arm in middle)
                for arm in ("initial", *middle):
                    if (
                        arm in ("continuation", branch)
                        and initial
                        and initial.status != "completed"
                    ):
                        continue
                    start = time.monotonic()
                    evidence = HarnessEvidence(
                        audit_requirements=True,
                        located_reads=routes_by_arm.get(arm, ()),
                        extractors=(
                            SnapshotCatalogueEvidence(case.task.documents(arm != "initial")),
                        )
                        if args.catalogue_proof
                        else (),
                    )
                    raw = await upgrade.turn(
                        folder / (arm + ".db" if arm in ("cold", branch) else "session.db"),
                        revised=arm in ("continuation", branch),
                        reuse_receipts=arm == "verified"
                        or (
                            (compare_located or compare_repair or compare_handoff)
                            and arm != "initial"
                        ),
                        config=replace(config, source_read_handoff=arm == "handoff"),
                        model=model,
                        transport=transport,
                        evidence=evidence,
                        task=cold_task(case.task) if arm == "cold" else case.task,
                    )
                    write(folder / f"{arm}.json", raw)
                    stage = Stage.model_validate(raw)
                    observed = measure(stage, case, initial, revised=arm != "initial")
                    observed["elapsed_seconds"] = round(time.monotonic() - start, 3)
                    observed["reused"] = raw.get("reused", [])
                    if compare_handoff:
                        observed["backend_reads"] = stage.reads
                    metrics[arm] = observed
                    if arm == "initial":
                        initial = stage
                        if paired and stage.status == "completed":
                            # 上轮 send 关库后备份, 两个修订臂从完全相同的已接受事件出发。
                            await asyncio.to_thread(
                                clone, folder / "session.db", folder / f"{branch}.db"
                            )
                    print(case.name, n, arm, stage.status, stage.failures, flush=True)
                summary.append(
                    {
                        "case": case.name,
                        "repetition": n,
                        "stages": metrics,
                        "pair_passed": all(
                            metrics.get(k, {}).get("passed") is True
                            for k in ("initial", "continuation")
                        ),
                        "stable_preserved": (
                            metrics["continuation"]["stable_correct"]
                            if "continuation" in metrics
                            and metrics["initial"]["stable_correct"] is True
                            else None
                        ),
                    }
                )
                if paired:
                    summary[-1][f"{branch}_pair_passed"] = (
                        metrics["initial"]["passed"] is True
                        and metrics.get(branch, {}).get("passed") is True
                    )
                write(out / "summary.json", summary)
    finally:
        await transport.client.aclose()
    return int(
        any(not row["pair_passed"] or row.get(f"{branch}_pair_passed") is False for row in summary)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument(
        "--compare-located",
        action="store_true",
        help="从同一首版比较普通重验和声明两步取证,两个修订组均可复用回执",
    )
    comparisons.add_argument(
        "--compare-query-repair",
        action="store_true",
        help="两组均启用两步取证,仅实验组允许空查询后的局部修订",
    )
    comparisons.add_argument(
        "--compare-source-reads",
        action="store_true",
        help="默认比较同路径的新旧版本, 两个修订组均可重验旧回执",
    )
    parser.add_argument("--case", choices=("migration", "upgrade", "editions"))
    comparisons.add_argument(
        "--compare-receipts", action="store_true", help="从同一首版备份配对比较正常读取和按内容复用"
    )
    parser.add_argument("--catalogue-proof", action="store_true", help="核验完整目录回执")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--out", type=Path, default=Path(".weavria/revision-delivery/batch-1"))
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=3)
    raise SystemExit(asyncio.run(run(parser.parse_args())))
