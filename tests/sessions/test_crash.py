"""Real process death at durable boundaries; no simulated catch/finally recovery."""

import asyncio
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from weavria.core import FinishAction, ModelTurn, SessionRequest
from weavria.models import ModelCapabilities
from weavria.sessions import SessionEngine, SessionInterruptedError
from weavria.tools import ToolRegistry

CHILD = r"""
import asyncio, os, sys
from datetime import timedelta
from pathlib import Path
from pydantic import BaseModel
from weavria.core import ModelTurn, FinishAction, ToolBatch, ToolCallAction, RunEnded
from weavria.models import ModelCapabilities
from weavria.sessions import SessionEngine, SQLiteSessionStore
from weavria.tools import PolicyDecision, ToolRegistry, TypedTool
from weavria.runtime import SystemClock
point=sys.argv[2]
extension_variant = sys.argv[3] if len(sys.argv) > 3 else None
crash_fork=False
class In(BaseModel):
    value: str
class Out(BaseModel):
    value: str
async def produce(args, context):
    if point == 'tool': os._exit(73)
    if point.startswith('resume'): os._exit(74)
    return Out(value=args.value)
class CrashStore(SQLiteSessionStore):
    async def begin(self,*args,**kwargs):
        claim=await super().begin(*args,**kwargs)
        if point=='input': os._exit(73)
        return claim
    async def put(self,*args,**kwargs):
        snapshot=await super().put(*args,**kwargs)
        if point=='artifact': os._exit(73)
        return snapshot
    async def record_resolution(self,resolution,**kwargs):
        await super().record_resolution(resolution,**kwargs)
        settled = resolution.stage=='execution'
        if (point in ('boundary','object-boundary') or crash_fork) and settled: os._exit(73)
    async def append(self,event):
        await super().append(event)
        if point in ('admitted-mixed','admitted-gated') and event.data.kind=='batch_admitted':
            os._exit(73)
        if point=='before-admission' and event.data.kind=='turn_decided': os._exit(73)
        if point=='finish' and isinstance(event.data,RunEnded): os._exit(73)
class Provider:
    capabilities=ModelCapabilities(True,True)
    async def generate_session(self,request):
        if point in ('object-boundary','resume-object'):
            assert request.current.task.json_object_fields==('quote',)
        if point=='model': os._exit(73)
        if request.current.history:
            if point=='accepted': os._exit(73)
            assert 'actual source' in request.current.model_dump_json()
            return ModelTurn(decision=FinishAction(output='actual answer'))
        action=ToolCallAction(call_id='call',tool_name='produce',
                             arguments={'value':'actual source'})
        if point.endswith(('-mixed','-gated')):
            effect=action.model_copy(update={'call_id':'effect','tool_name':'publish'})
            return ModelTurn(decision=ToolBatch(calls=(action,effect)))
        return ModelTurn(decision=ToolBatch(calls=(action,)))
class Revoked:
    async def authorize(self,*args):
        return PolicyDecision(False, 'revoked/1', 'revoked')
class ExpiredClock(SystemClock):
    def now(self):
        return super().now()+timedelta(days=1)
async def main():
    global crash_fork
    config={}
    composing = extension_variant and extension_variant.startswith('binding-')
    if point.startswith('fork-') or composing or extension_variant=='conditional':
        from weavria.context import ContextCompilerConfig, HistoryRetrievalConfig
        from weavria.models import OpenAICompatibleConfig, OpenAICompatibleTokenCounter
        config={
            'context_compiler': ContextCompilerConfig(window_tokens=32000,output_tokens=256),
            'token_counter': OpenAICompatibleTokenCounter(
                OpenAICompatibleConfig(model='fixture',max_output_tokens=256),
                encoding='cl100k_base'),
            'history_retrieval': HistoryRetrievalConfig() if point=='fork-resume' else None,
        }
    if extension_variant=='conditional':
        from examples.conditional_material import PublishedFile
        from weavria.harness import ExtensionAssembly, HarnessExtensions
        import hashlib
        data=b'original request'
        source=PublishedFile('docs',Path(sys.argv[1]).parent,hashlib.sha256(data).hexdigest())
        (source.directory/source.revision).write_bytes(data)
        config['extensions']=HarnessExtensions(ExtensionAssembly((source.extension(conditional=True),)))
    elif composing:
        from examples.extension_composition import compose_documents
        from weavria.harness import HarnessExtensions
        config['extensions'] = HarnessExtensions(compose_documents(
            {'manual': 'original request'},
            provider='all' if extension_variant=='binding-changed' else 'unique',
            reverse=extension_variant=='binding-shuffled'))
    elif extension_variant:
        from examples.harness_extensions import trace_extension
        from dataclasses import replace
        from weavria.harness import HarnessExtensions
        trace = trace_extension([])
        if extension_variant == 'changed':
            trace = replace(trace, descriptor=trace.descriptor.model_copy(update={'version': '2'}))
        config['extensions'] = HarnessExtensions((trace,))
    tool=TypedTool(name='produce',version='1',description='produce evidence',
                   input_type=In,output_type=Out,execute=produce)
    tools=(tool,)
    if point.endswith(('-mixed','-gated')):
        # 受限工具排在第二位。恢复必须在派发第一个读取前就拒绝整个批次。
        tools+=(TypedTool(name='publish',version='1',description='publish result',
                          input_type=In,output_type=Out,execute=produce,
                          behavior='side_effect' if point.endswith('-mixed') else 'read_only',
                          approval_required=point.endswith('-gated')),)
    if point=='resume' and extension_variant=='enable-retry':
        config['read_retry_experience']=True
    engine=SessionEngine(Path(sys.argv[1]),model=Provider(),
                         tools=ToolRegistry(tools),
                         clock=ExpiredClock() if point=='resume-expired' else None,
                         policy=Revoked() if point=='resume-revoked' else None, **config)
    engine.store=CrashStore(Path(sys.argv[1]), clock=engine._clock)
    async with engine:
        if point=='fork-boundary':
            await engine.create('s')
            parent=await engine.send('s','parent')
            await engine.store.fork('s',parent.run_id,'fork')
            crash_fork=True
            await engine.send('fork','child')
        elif point=='fork-resume':
            old=(await engine.store.history('fork'))[-1]
            assert old.status=='interrupted'
            result=await engine.resume('fork',old.run_id)
            assert result.report.output=='actual answer'
            facts=[e.data.event.data.kind for e in await engine.store.events('fork')
                   if e.data.kind=='run_event']
            assert facts.count('tool_started')==1 and facts.count('model_started')==2
        elif point.startswith('resume'):
            old, = await engine.store.history('s')
            if point in ('resume','resume-object'):
                a,b=await asyncio.gather(engine.resume('s',old.run_id),
                                         engine.resume('s',old.run_id), return_exceptions=True)
                from weavria.sessions import SessionBusyError
                assert isinstance(b, SessionBusyError), b
                if isinstance(a, BaseException): raise a
                assert a.run_id==old.run_id and a.report.output=='actual answer', a
                events=await engine.store.events('s')
                assert sum(e.data.kind=='resume_claimed' for e in events)==1
                facts=[e.data.event.data.kind for e in events if e.data.kind=='run_event']
                assert facts.count('model_started')==2 and facts.count('tool_started')==1
                assert facts.count('run_started')==1
                if extension_variant=='conditional':
                    first=await engine.store.explain_extension_request('s',old.run_id,1)
                    second=await engine.store.explain_extension_request('s',old.run_id,2)
                    assert first.material_reads==second.material_reads
                    assert second.material_reads[0].outcome=='loaded' and source.full_reads==1
                assert (await engine.store.history('s'))[0].status=='completed'
            else:
                from weavria.sessions import SessionConflictError
                try:
                    await engine.resume('s',old.run_id)
                except SessionConflictError as error:
                    print(error)
                else:
                    raise AssertionError('unsafe resume succeeded')
        else:
            await engine.create('s')
            fields=('quote',) if point=='object-boundary' else ()
            result=await engine.send('s','original request', input_id='original',
                                     json_object_fields=fields)
        if point=='baseline':
            events=await engine.store.events('s')
            facts=[e.data.event.data.kind for e in events if e.data.kind=='run_event']
            assert result.report.output=='actual answer'
            assert facts.count('model_started')==2 and facts.count('tool_started')==1
async def semantic_main():
    from weavria.context import ContextCompilerConfig
    from weavria.core import ModelResponse
    from weavria.harness import (
        AgentHarness, CapabilityNeed, CompletionCriterion, HarnessConfig, InformationNeed,
        TaskSpecification,
    )
    from weavria.models import FakeModelProvider, OpenAICompatibleConfig
    from weavria.models import OpenAICompatibleTokenCounter
    from weavria.runtime import RunLimits
    original_record=SQLiteSessionStore.record_resolution
    async def crash_at_commit(self,resolution,**kwargs):
        await original_record(self,resolution,**kwargs)
        if resolution.stage=='execution': os._exit(73)
    if point in ('semantic-boundary', 'semantic-clarification-boundary'):
        SQLiteSessionStore.record_resolution=crash_at_commit
    original_append=SQLiteSessionStore.append
    async def crash_at_work_receipt(self,event):
        await original_append(self,event)
        if event.data.kind=='tool_recorded':
            receipts=await self.run_records('s',event.run_id)
            if len(receipts)==(2 if point=='semantic-recorded-boundary' else 1):
                os._exit(73)
    open_batch=point.startswith(('semantic-partial-','semantic-recorded-'))
    if open_batch and point.endswith('-boundary'):
        SQLiteSessionStore.append=crash_at_work_receipt
    async def check_view(args, context):
        assert point in ('semantic-partial-resume','semantic-recorded-boundary')
        assert context.task_view.progress['working_state']['revision']==0
        return Out(value=args.value)
    class SemanticProvider:
        capabilities=ModelCapabilities(True,True)
        async def generate_session(self,request):
            if point=='semantic-clarification-boundary' and request.current.task.revision==1:
                return ModelTurn(decision=FinishAction(output='Which language?'))
            work=request.current.task_model_view.progress['working_state']
            if point.endswith('-resume'):
                if point=='semantic-clarification-resume':
                    assert request.current.task.revision==2

                assert work['revision']==1 and work['notes'][0]['summary']=='Check second case'
                if open_batch:
                    assert [c.call_id for c in request.current.feedback.calls]==['work','check']
                    assert [c.status for c in request.current.feedback.calls]==['succeeded']*2
                return ModelTurn(decision=FinishAction(output='resumed with working state'))
            assert work['revision']==0
            work_action=ToolCallAction(call_id='work',tool_name='propose_work',arguments={
                'notes':[{'kind':'plan','summary':'Check second case'}]})
            check_action=ToolCallAction(call_id='check',tool_name='check_view',
                                        arguments={'value':'bound view'})
            return ModelTurn(decision=ToolBatch(
                calls=(work_action,check_action) if open_batch else (work_action,)))
    spec=TaskSpecification(route='direct',intent='Answer',goal='Explain',
        completion_criteria=(CompletionCriterion(kind='response',description='Answer'),))
    if open_batch:
        spec=TaskSpecification(route='execute', intent='Check', goal='Explain',
            information_needs=(InformationNeed(description='Check bound work', source='external',
                capability_names=('check_view',)),),
            capability_needs=(CapabilityNeed(name='check_view',purpose='Check bound work',
                necessity='required'),),
            completion_criteria=(
                CompletionCriterion(kind='response',description='Answer'),
                CompletionCriterion(kind='capability_result',description='Check',
                    capability='check_view'),))
    def declare(specification):
        return ModelResponse(action=ToolCallAction(
            call_id='interpret',tool_name='declare_task_specification',
            arguments=specification.model_dump(mode='json')))
    if point=='semantic-clarification-boundary':
        from weavria.harness import (
            ClarificationAnswerOption, ClarificationQuestionCandidate, ClarificationResolution,
            IntentHypothesis, IntentUncertainty,
        )
        ambiguity='Language unspecified'
        choices=('chinese','english')
        clarify=TaskSpecification(route='clarify',intent='Clarify',goal='Ask language',
            ambiguities=(ambiguity,),
            completion_criteria=(CompletionCriterion(kind='clarification',description='Ask'),),
            uncertainty=IntentUncertainty(
                hypotheses=tuple(IntentHypothesis(hypothesis_id=n,interpretation=n,
                    intended_route='direct',outcome_key=n,support_weight=50) for n in choices),
                candidate_questions=(ClarificationQuestionCandidate(question_id='language',
                    question_text='Which language?',target_ambiguities=(ambiguity,),
                    answer_options=tuple(ClarificationAnswerOption(answer_id=n,label=n,
                        hypothesis_ids=(n,)) for n in choices)),)))
        resolved=spec.model_copy(update={
            'clarification_resolution':ClarificationResolution(
                question_id='language',answer_id='chinese'),
            'resolved_outcome_key':'chinese',
        })
        reasoning=FakeModelProvider((declare(clarify),declare(resolved)))
    else:
        reasoning=FakeModelProvider((declare(spec),) if point.endswith('-boundary') else ())
    counter=OpenAICompatibleTokenCounter(
        OpenAICompatibleConfig(model='fake',max_output_tokens=256,context_window_tokens=64000),
        encoding='cl100k_base')
    profile=HarnessConfig(configuration_id='resume-test/1',working_records=True,
        context=ContextCompilerConfig(window_tokens=64000,output_tokens=256),
        limits=RunLimits(max_request_bytes=64001 if point=='semantic-clarification-changed'
                         else 64000))
    check=TypedTool(name='check_view',version='1',description='Read bound model view',
                    input_type=In,output_type=Out,execute=check_view)
    async with AgentHarness.from_config(Path(sys.argv[1]),config=profile,
            model=SemanticProvider(),tools=ToolRegistry((check,) if open_batch else ()),
            token_counter=counter,
            reasoning_model=reasoning,reasoning_counter=counter) as harness:
        if point=='semantic-boundary' or (open_batch and point.endswith('-boundary')):
            await harness.create('s')
            await harness.send('s','Explain the rule',input_id='original')
        elif point=='semantic-clarification-boundary':
            await harness.create('s')
            await harness.send('s','Explain the rule',input_id='original')
            head,=await harness.sessions.store.pending_clarifications('s')
            await harness.send('s','Chinese',input_id='answer',
                               clarification_id=head.pending_clarification.clarification_id)
        else:
            old=(await harness.sessions.store.history('s'))[-1]
            if point in ('semantic-conflict','semantic-clarification-changed'):
                from weavria.sessions import SessionConflictError
                try:
                    await harness.resume('s',old.run_id)
                except SessionConflictError as error:
                    print(error)
                    return
                raise AssertionError('stale semantic head accepted')
            result=await harness.resume('s',old.run_id)
            assert result.session.run_id==old.run_id
            assert result.session.report.output=='resumed with working state', result
            if open_batch:
                events=await harness.sessions.store.events('s',limit=256)
                starts=[e.data.event.data.call_id for e in events if e.data.kind=='run_event'
                    and e.data.event.data.kind=='tool_started']
                assert starts==['work','check']
            assert not reasoning.requests
asyncio.run(semantic_main() if point.startswith('semantic-') else main())
"""


class Continue:
    capabilities = ModelCapabilities(True, True)

    async def generate_session(self, request: SessionRequest) -> ModelTurn:
        assert request.conversation.turns
        return ModelTurn(decision=FinishAction(output="continued with preserved history"))


@pytest.mark.parametrize("point", ["input", "model", "tool", "artifact", "accepted", "finish"])
async def test_reopen_preserves_exact_acceptance_boundary_after_process_death(
    tmp_path: Path, point: str
) -> None:
    path = tmp_path / "session.db"
    result = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", CHILD, str(path), point],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 73, result.stderr
    async with SessionEngine(path, model=Continue(), tools=ToolRegistry(())) as engine:
        history = await engine.store.history("s")
        assert len(history) == 1 and history[0].user == "original request"
        old = history[0]
        if point == "finish":
            assert old.status == "completed" and old.assistant == "actual answer"
            duplicate = await engine.send("s", "original request", input_id="original")
            assert duplicate.run_id == old.run_id and duplicate.report.output == "actual answer"
        else:
            assert old.status == "interrupted" and old.assistant is None
            with pytest.raises(SessionInterruptedError):
                await engine.send("s", "original request", input_id="original")
        if point in ("tool", "artifact"):
            assert old.unfinished_call_ids == ("call",) and old.calls == ()
        if point in ("accepted", "finish"):
            assert len(old.calls) == 1 and old.calls[0].artifact is not None
            reference = old.calls[0].artifact
            source = await engine.store.get(reference.run_id, reference.artifact_id)
            assert source.value == {"value": "actual source"}
        elif point != "finish":
            assert old.calls == ()
        continued = await engine.send("s", "continue", input_id="next")
        assert continued.report.output == "continued with preserved history"
        assert len(await engine.store.history("s")) == 2


@pytest.mark.parametrize(
    ("crash", "resume", "reason"),
    [
        ("boundary", "resume", ""),
        ("object-boundary", "resume-object", ""),
        ("fork-boundary", "fork-resume", ""),
        ("semantic-boundary", "semantic-resume", ""),
        ("semantic-partial-boundary", "semantic-partial-resume", ""),
        ("semantic-recorded-boundary", "semantic-recorded-resume", ""),
        ("semantic-clarification-boundary", "semantic-clarification-resume", ""),
        (
            "semantic-clarification-boundary",
            "semantic-clarification-changed",
            "resume_configuration_changed",
        ),
        ("semantic-boundary", "semantic-conflict", "resume_task_version_changed"),
        ("before-admission", "resume-unsafe", "resume_unsafe_boundary"),
        ("admitted-mixed", "resume-mixed", "resume_requires_replay_safe_reads"),
        ("admitted-gated", "resume-gated", "resume_admission_changed"),
        ("tool", "resume-unsafe", "resume_unsafe_boundary"),
        ("artifact", "resume-unsafe", "resume_unsafe_boundary"),
        ("accepted", "resume-unsafe", "resume_unsafe_boundary"),
        ("boundary", "resume-revoked", "resume_source_authorization_revoked"),
        ("boundary", "resume-expired", "resume_budget_exhausted"),
    ],
)
async def test_resume_validates_durable_boundary(
    tmp_path: Path, crash: str, resume: str, reason: str
) -> None:
    path = tmp_path / "resume.db"

    async def run(point: str) -> subprocess.CompletedProcess[str]:
        return await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", CHILD, str(path), point],
            capture_output=True,
            text=True,
            timeout=10,
        )

    interrupted = await run(crash)
    assert interrupted.returncode == 73, interrupted.stderr
    if resume == "semantic-conflict":
        # 注入比结算边界更新的语义版本, 验证恢复者不会覆盖当前语义头。
        with sqlite3.connect(path) as conn:
            conn.execute(
                """UPDATE semantic_heads SET data=json_set(data,'$.version.semantic_sequence',
                   json_extract(data,'$.version.semantic_sequence')+1)"""
            )
    resumed = await run(resume)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.stdout.strip() == reason


async def test_uninterrupted_baseline_matches_resume_call_counts(tmp_path: Path) -> None:
    result = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", CHILD, str(tmp_path / "baseline.db"), "baseline"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "versions",
    [
        ("original", "changed", "original"),
        ("original", "changed", "enable-retry"),
        ("binding-original", "binding-changed", "binding-shuffled"),
        ("conditional", "changed", "conditional"),
    ],
)
async def test_resume_requires_original_extension_assembly(
    tmp_path: Path, versions: tuple[str, str, str]
) -> None:
    path = tmp_path / "extensions.db"
    for point, version, expected_code in (
        ("boundary", versions[0], 73),
        ("resume-different", versions[1], 0),
        ("resume", versions[2], 0),
    ):
        result = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", CHILD, str(path), point, version],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == expected_code, result.stderr
        if point == "resume-different":
            assert result.stdout.strip() == "resume_configuration_changed"
