"""Regressions for displayed body text, including previously excluded summaries."""
import copy
import json

import pytest
from PIL import Image

from presentation_bench.pointing import binding as binding
from presentation_bench.pointing import grounding as grounding
from presentation_bench.pointing import scoring as highlight
from presentation_bench.pointing import evaluate as video
from presentation_bench.pointing.speech import validate_plan
from presentation_bench.worker import pointing_metrics


SPEECH = '普通化学反应中，每种原子的数目保持不变，改变的是组合方式。'


def body(role='body', time=0):
    row = grounding.validate_objects({'objects':[{
        'metric_quote':'每种原子的数目不变', 'series_quote':'', 'value_quote':'', 'unit_quote':'',
        'object_kind':'text', 'content_role':role, 'role_reason':'页面列出的完整结论',
        'bbox':[100,200,700,300], 'evidence':'正文完整陈述原子数目不变'}]}, (100,100))[0]
    return {**row, 'grounding_check':{'status':'confirmed'},
            'reference_time':time, 'reference_frame_id':f'f{time}'}


@pytest.mark.parametrize('audio_kind', ['target','unknown','exclude'])
def test_summary_survives_full_pipeline_even_with_legacy_exclusion(tmp_path, monkeypatch, audio_kind):
    source=tmp_path/'video.mp4';source.write_bytes(b'fixture')
    image=tmp_path/'frame.png';Image.new('RGB',(100,100),'white').save(image)
    frames=[{'id':f'f{i}','time':float(i),'path':str(image),'sha256':video.sha256(image)} for i in range(2)]
    transcript=[{'id':'u0','start':0.,'end':2.,'text':SPEECH}]
    identity={'metric':'每种原子的数目保持不变','series':'','value':'','unit':''} if audio_kind=='target' else dict.fromkeys(('metric','series','value','unit'),'')
    plan=validate_plan({'segments':[{'kind':audio_kind,'utterance_ids':['u0'],'measurement':'other',
                                    'identity':identity,'reason':'总结陈述'}]},transcript)
    manifest={'video':str(source),'video_sha256':video.sha256(source),'duration':2.,
              'source_fps':25,'sampling_hz':5.,'sampling':{'hz':5.},
              'frames':frames,'audio_only_context':transcript}
    monkeypatch.setattr(video,'prepare_media',lambda *a:manifest)
    monkeypatch.setattr(video.pointing_video_speech,'freeze',lambda *a:copy.deepcopy(plan))
    monkeypatch.setattr(video.pointing_scene,'assign_pages',lambda *a,**kw:(
        [{'id':'p0','anchor':frames[0],'frames':frames}],
        [{'frame_id':f['id'],'page_id':'p0'} for f in frames]))
    monkeypatch.setattr(grounding,'choose_references',lambda *a:([frames[0]],{}))
    monkeypatch.setattr(grounding,'observe',lambda *a:[body('title'),body()])
    calls=[]
    class Client:
        def __init__(self,*a,**kw):pass
        def request(self,name,prompt,content,**kw):
            tasks=json.loads(content[0]['text'])['tasks'];calls.extend(tasks)
            assert tasks[0]['speech_text']==SPEECH
            assert tasks[0]['objects'][0]['content_role']=='title'
            assert not tasks[0]['objects'][0]['eligible']
            assert tasks[0]['objects'][1]['eligible']
            return kw['validate_response']({'matches':[{'task_index':0,'object_id':'p0_o001',
                'match_status':'matched','reason':'语音总结对应正文原子数目不变'}]})
    monkeypatch.setattr(video,'Recorder',Client)
    judged=[]
    def judge(client,scope,base,targets,speech,out):
        judged.append(scope)
        assert all(t['content_role']=='body' and t['status']=='located' for t in targets)
        assert scope['audio_only_context'][0]['text']==SPEECH
        return {'status':'not_pointing','gesture_presence':'absent','reason':'测试可见手部未指示','evidence':[]}
    monkeypatch.setattr(video,'highlight_evaluate',judge)
    from presentation_bench.pointing import report as pointing_video_report
    monkeypatch.setattr(pointing_video_report,'publish_report',lambda out:out/'report.html')
    result=video.run(source,tmp_path/'run')
    assert len(calls)==len(judged)==1
    assert result['excluded_speech']==[]
    assert result['speech_segments'][0]['text']==SPEECH
    assert result['speech_segments'][0]['matched_body_texts']==['每种原子的数目不变']
    assert result['speech_segments'][0]['located_target_frames']==2
    assert result['summary']['B']['not_pointing']==1
    assert result['summary']['B']['miss']==result['summary']['B']['unknown']==0


@pytest.mark.parametrize('role,status', [('title','title_only'),('uncertain','role_uncertain')])
def test_unresolved_roles_are_retained_as_context_but_never_drawn(tmp_path, role, status):
    candidate=body(role)
    video.write_json(tmp_path/'page_registry.json',[{'page_id':'p0','bars':[candidate]}])
    segment={'id':'s0','start':0,'end':1,'kind':'exclude','identity':dict.fromkeys(('metric','series','value','unit'),''),
             'measurement':'other','text':SPEECH}
    targets=[{'frame_id':'f0','status':'unknown','page_id':'p0'}]
    class Client:
        def request(self,name,prompt,content,**kw):
            task=json.loads(content[0]['text'])['tasks'][0]
            assert len(task['objects'])==1 and not task['objects'][0]['eligible']
            return kw['validate_response']({'matches':[{'task_index':0,'object_id':None,
                'match_status':status,'reason':'对应内容仅为标题或角色待确认'}]})
    result=binding.resolve(Client(),{'frames':[{'id':'f0','time':0}],'audio_only_context':[]},[segment],targets,tmp_path)
    assert result[0]['status']=='unknown' and not result[0].get('bar_bbox_pixels')
    judgment=binding.unresolved_judgment(result)
    assert judgment['status']==('not_applicable' if role=='title' else 'unknown')
    assert judgment['target_matching'][0]['match_status']==status


@pytest.mark.parametrize('role,eligible', [('title',False),('uncertain',False),('body',False)])
def test_model_cannot_select_title_unverified_or_ambiguous_body(role, eligible):
    tasks=[{'id':'s0','speech_text':SPEECH,'objects':[
        {'object_id':'o0','content_role':role,'eligible':eligible}]}]
    with pytest.raises(ValueError,match='confirmed body'):
        binding.validate_bindings({'matches':[{'id':'s0','object_id':'o0',
            'match_status':'matched','reason':'主题相同'}]},tasks)


def test_binding_retry_reports_all_invalid_choices_with_per_task_allowlists():
    tasks = [{'id':f's{i}', 'speech_text':SPEECH, 'objects':[
        {'object_id':f'blocked_{i}', 'content_role':'body', 'eligible':False},
        {'object_id':f'allowed_{i}', 'content_role':'body', 'eligible':True}]} for i in range(2)]
    rows = [{'task_index':i, 'object_id':f'blocked_{i}', 'match_status':'matched',
             'reason':'候选语义相近但尚未确认唯一位置'} for i in range(2)]
    with pytest.raises(ValueError, match='confirmed body') as exc:
        binding.validate_indexed_bindings({'matches':rows}, tasks)
    diagnostic = json.loads(str(exc.value).split(': ', 1)[1])
    assert [r['task_index'] for r in diagnostic] == [0, 1]
    assert [r['allowed_object_ids'] for r in diagnostic] == [['allowed_0'], ['allowed_1']]
    corrected = [{**r, 'object_id':None, 'match_status':'ambiguous'} for r in rows]
    result = binding.validate_indexed_bindings({'matches':corrected}, tasks)
    assert [r['speech_quote'] for r in result] == [SPEECH, SPEECH]
    assert all(r['object_id'] is None for r in result)


def test_unresolved_context_object_never_becomes_a_scored_target():
    tasks = [{'id':'s0', 'speech_text':SPEECH, 'objects':[
        {'object_id':'o0', 'content_role':'body', 'eligible':False}]}]
    raw = {'matches':[{'task_index':0, 'object_id':'o0',
                       'match_status':'role_uncertain', 'reason':'语义相关但目标位置未确认'}]}
    result = binding.validate_indexed_bindings(raw, tasks)[0]
    assert result['object_id'] is None and result['unresolved_object_id'] == 'o0'
    assert result['match_status'] == 'role_uncertain'
    assert raw['matches'][0]['object_id'] == 'o0'
    raw['matches'][0]['object_id'] = 'invented'
    with pytest.raises(ValueError, match='compatible supplied'):
        binding.validate_indexed_bindings(raw, tasks)


@pytest.mark.parametrize('role', ['title','uncertain'])
def test_exact_audio_identity_cannot_bypass_body_role(tmp_path, monkeypatch, role):
    frames=[{'id':'f0','time':0}]
    candidate=body(role)
    monkeypatch.setattr(grounding,'choose_references',lambda *a:([frames[0]],{}))
    monkeypatch.setattr(grounding,'observe',lambda *a:[candidate])
    spoken={'f0':{'status':'resolved','identity':{'metric':candidate['metric_quote'],'series':''},'measurement':'other'}}
    rows=grounding.fixed_targets(None,{'frames':frames},tmp_path,spoken,tmp_path,
        page_assigner=lambda *a:([{'id':'p0','anchor':frames[0],'frames':frames}],[{'frame_id':'f0','page_id':'p0'}]))
    assert rows[0]['status']=='unknown' and rows[0]['bar_bbox_pixels'] is None
    assert json.loads((tmp_path/'page_registry.json').read_text())[0]['bars'][0]['content_role']==role


def test_role_recheck_can_recover_body_and_retains_uncertainty(tmp_path):
    image=tmp_path/'frame.png';Image.new('RGB',(100,100),'white').save(image)
    rows=[body('uncertain'),{**body(),'candidate_id':'v001'}]
    class Client:
        def request(self,*a):
            return {'objects':[
                {'object_id':'v000','status':'confirmed','content_role':'body','reason':'是列出的具体结论，不是标题'},
                {'object_id':'v001','status':'uncertain','content_role':'uncertain','reason':'边界和角色需复核'}]}
    retained,_=grounding.verify_objects(Client(),{'path':str(image)},tmp_path,rows,tmp_path,'role')
    assert len(retained)==2
    assert grounding.is_body_target(retained[0])
    assert not grounding.is_body_target(retained[1])


def test_later_body_confirmation_does_not_disappear_or_backdate():
    early=body('uncertain',0);later=body('body',1)
    merged=grounding.merge_catalog([early],[later])
    assert merged==[early,later]
    assert not any(grounding.is_body_target(r) for r in merged if r['reference_time']<=0)
    assert [r for r in merged if grounding.is_body_target(r)]==[later]


def test_unindicated_requires_visible_absence_and_chunk_uncertainty_is_preserved():
    value={'status':'not_pointing','reason':'手部可见，仅自然摆动','observed_gestures':['non_deictic'],
           'evidence':[{'frame_id':'f0','observation':'双手自然下垂'}]}
    absent=highlight.validate_judgment(value,[{'id':'f0','time':0}])
    assert absent['gesture_presence']=='absent'
    for gesture in ('unknown','index_point'):
        with pytest.raises(ValueError,match='not_pointing requires'):
            highlight.validate_judgment({**value,'observed_gestures':[gesture]},[{'id':'f0','time':0}])
    with pytest.raises(ValueError,match='observed indicating'):
        highlight.validate_judgment({**value,'status':'miss'},[{'id':'f0','time':0}])
    unknown={**absent,'status':'unknown','observed_gestures':['unknown']}
    hit={**absent,'status':'hit','observed_gestures':['index_point']}
    assert highlight.combine_chunks([absent,absent])['status']=='not_pointing'
    assert highlight.combine_chunks([absent,unknown])['status']=='unknown'
    assert highlight.combine_chunks([absent,hit])['status']=='hit'


def test_unindicated_is_separate_from_accuracy_and_unknown_rate():
    observation={'primary_branch':'B','version':video.VERSION,'sampling_hz':5,'score_weights':highlight.WEIGHTS,
                 'speech_segments':[{'B':{'status':s}} for s in ['hit','miss','not_pointing','not_applicable']]}
    metric=pointing_metrics(observation,{'model':'test'})['pointing_accuracy_b']
    assert metric['value']==50 and metric['n']==2
    assert metric['details']['counts']['not_pointing']==1
    assert metric['details']['unknown_rate']==0
    assert metric['details']['score_scope']=='known_segments'
    assert metric['details']['completion_rate']==pytest.approx(2/3)
    observation['speech_segments']=[{'B':{'status':'not_pointing'}}]
    metric=pointing_metrics(observation,{'model':'test'})['pointing_accuracy_b']
    assert metric['value'] is None and metric['n']==0


@pytest.mark.parametrize('statuses,accuracy,rate,eligible', [
    (['hit']*2+['not_pointing']*8,100,20,10),
    (['miss']*2+['not_pointing']*8,0,20,10),
    (['hit','near','miss','not_pointing','unknown','not_applicable'],50,75,4),
    (['not_pointing']*3+['unknown'],None,0,3),
    (['unknown','not_applicable'],None,None,0),
])
def test_pointing_rate_counts_actions_without_rewarding_or_penalizing_accuracy(statuses, accuracy, rate, eligible):
    observation={'primary_branch':'B','version':video.VERSION,'sampling_hz':5,'score_weights':highlight.WEIGHTS,
                 'speech_segments':[{'B':{'status':s}} for s in statuses]}
    metrics=pointing_metrics(observation,{'model':'test'})
    assert metrics['pointing_accuracy_b']['value']==accuracy
    assert metrics['pointing_rate']['value']==rate
    assert metrics['pointing_rate']['n']==eligible
    assert metrics['pointing_rate']['details']['role']=='supplementary'
    assert metrics['pointing_rate']['details']['excluded_unknown']==statuses.count('unknown')
    assert metrics['pointing_rate']['details']['excluded_not_applicable']==statuses.count('not_applicable')


def test_pointing_rate_is_not_old_completion_rate_when_unknowns_exist():
    observation={'primary_branch':'B','version':video.VERSION,'sampling_hz':5,'score_weights':highlight.WEIGHTS,
                 'speech_segments':[{'B':{'status':s}} for s in ['hit','not_pointing','unknown']]}
    metrics=pointing_metrics(observation,{'model':'test'})
    assert metrics['pointing_rate']['value']==50
    assert metrics['pointing_accuracy_b']['details']['completion_rate']==pytest.approx(1/3)


