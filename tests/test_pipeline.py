"""Current public flow, subprocess resume, failure isolation and score reporting."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Barrier, Event, Lock

import pytest

from presentation_bench import batch, inputs, worker
from presentation_bench.common.data import load, result
from presentation_bench.common.media import extract, sha256
from presentation_bench.common import qwen_asr
from presentation_bench.content import facts
from presentation_bench.execution import execute_step, save
from presentation_bench.reporting import summarize


def prepare_case(tmp_path, monkeypatch, stages=None):
    video = tmp_path/'video.mp4'
    video.write_bytes(b'synthetic video identity')
    source = tmp_path/'videos.json'
    manifest = {'version':'visualbench_inputs_v1', 'videos':[{
        'model_id':'model-a', 'source_id':'source', 'question_id':'q1',
        'question':'2+3?', 'standard_answer':'5', 'video':video.name}]}
    if stages is not None: manifest['stages'] = stages
    save(source, manifest)
    config = inputs.prepare(source, tmp_path/'inputs', 'judge', 'http://localhost:8008/v1')
    monkeypatch.setattr(batch, 'probe', lambda _: {'duration':1.})
    return batch.read_config(config)


def metrics(stage):
    details = {'completion_rate':1}
    if stage == 'lip_sync': details.update(protocol_version='lip_sync_pass_rate_v1', rules_sha256='rules')
    return {name:result(75., n=1, unit='score_0_to_100', details=dict(details))
            for name in worker.STAGES[stage]}


def test_only_current_stages_and_standard_answers_are_accepted(tmp_path, monkeypatch):
    cfg = prepare_case(tmp_path, monkeypatch)
    assert cfg['stages'] == ['shared_content','pointing','avatar_quality','lip_sync']
    snapshot, samples = batch.prepare(cfg)
    sample = next(iter(samples.values()))
    assert sample['input']['fact_reference']['kind'] == 'standard_answer'
    assert sample['provenance']['source_id'] == 'source'
    assert any('/content/facts.py' in path for path in snapshot['files'])
    source = tmp_path/'videos.json'
    raw = load(source)
    for stage in ('facts','speech_visual','qa','jerk','rtf','gesture'):
        save(source, {**raw,'stages':[stage]})
        with pytest.raises(ValueError, match='supported stages'):
            inputs.prepare(source, tmp_path/('bad-'+stage), 'judge', 'http://localhost/v1')
        assert not (tmp_path/('bad-'+stage)).exists()
    save(source, {**raw,'videos':[{**raw['videos'][0],'reference':'portrait.png'}]})
    with pytest.raises(ValueError, match='reference-free'):
        inputs.prepare(source, tmp_path/'portrait', 'judge', 'http://localhost/v1')


def test_four_stages_complete_and_reports_link_to_evidence(tmp_path, monkeypatch):
    cfg = prepare_case(tmp_path, monkeypatch)
    out = tmp_path/'evaluation'
    calls = []
    def execute(directory, kind, payload, timeout, python):
        calls.append(payload['stage'])
        directory.mkdir(parents=True)
        if payload['stage'] == 'media': return {'evidence':'prepared-evidence.json'}, False
        assert kind == 'video_batch'
        if payload['stage'] in ('shared_content','pointing'):
            assert payload['evidence'] == 'prepared-evidence.json'
        report = directory/'report.html'; report.write_text('deterministic metric evidence')
        return {'metrics':metrics(payload['stage']), 'report':str(report)}, False
    monkeypatch.setattr(batch,'execute_batch_step',execute)
    # The scheduler's public default dispatch is bound at definition time.
    original = batch.evaluate_video
    monkeypatch.setattr(batch,'evaluate_video',lambda row,cfg,out,**kw: original(row,cfg,out,execute=execute,**kw))
    status = batch.run(cfg, out)
    assert status['status'] == 'complete'
    assert set(calls) == {'media',*worker.STAGES}
    report = load(out/'results.json')
    assert len(report['reports'][0]['metrics']) == 7
    assert len(report['summary']['model-a']) == 7
    page = (out/'index.html').read_text()
    for stage in worker.STAGES:
        assert f'/{stage}/report.html' in page
    assert (out/'scores.csv').read_text().splitlines()[0].startswith('model_id,source_id,')
    assert (out/'model_scores.csv').is_file()


def test_media_failure_isolated_from_visual_and_lip(tmp_path, monkeypatch):
    cfg = prepare_case(tmp_path, monkeypatch)
    calls = []
    def execute(directory, kind, payload, timeout, python):
        stage = payload['stage']; calls.append(stage)
        if stage == 'media': raise RuntimeError('ASR unavailable')
        return {'metrics':metrics(stage)}, False
    report = batch.evaluate_video(cfg['videos'][0],cfg,tmp_path/'out',execute)
    assert set(calls) == {'media','avatar_quality','lip_sync'}
    assert report['stages']['shared_content']['status'] == 'failed'
    assert report['metrics']['pointing_accuracy_b']['value'] is None
    assert report['metrics']['pointing_accuracy_b']['unit'] == 'score_0_to_100'
    assert report['metrics']['avatar_visual_quality']['value'] == 75
    assert report['metrics']['lip_sync_quality']['value'] == 75


def test_independent_stages_overlap_and_failure_does_not_erase_success(tmp_path, monkeypatch):
    cfg = prepare_case(tmp_path, monkeypatch, ['avatar_quality','lip_sync'])
    barrier = Barrier(2)
    def execute(directory, kind, payload, timeout, python):
        barrier.wait(timeout=5)
        if payload['stage'] == 'lip_sync': raise RuntimeError('GPU failed')
        return {'metrics':metrics(payload['stage'])}, False
    report = batch.evaluate_video(cfg['videos'][0],cfg,tmp_path/'out',execute)
    assert report['stages']['avatar_quality']['status'] == 'complete'
    assert report['stages']['lip_sync']['status'] == 'failed'


def test_absent_video_retains_denominator_and_never_calls_models(tmp_path, monkeypatch):
    cfg = prepare_case(tmp_path, monkeypatch)
    row = {**cfg['videos'][0], 'generation_status':'missing'}
    def forbidden(*args): raise AssertionError('no video must not call a model')
    report = batch.evaluate_video(row,cfg,tmp_path/'out',forbidden)
    assert all(m['value'] is None for m in report['metrics'].values())
    assert all(s['status']=='missing_input' for s in report['stages'].values())
    summary, errors = summarize([report],cfg)
    assert not errors
    assert summary['model-a']['visual_fact_accuracy']['expected_cases'] == 1
    assert summary['model-a']['visual_fact_accuracy']['value'] is None


def test_source_balancing_and_incomplete_observations():
    rows = []
    for source,questions,value in [('a',3,100),('b',1,0)]:
        for q in range(questions):
            rows.append({'id':f'{source}{q}','model_id':'m','source_id':source,'question_id':str(q),
                'repeat_id':1,'metrics':{'avatar_visual_quality':result(value,n=1,unit='score_0_to_100',
                    details={'completion_rate':1})}})
    cfg={'videos':rows,'sources':[{'id':s,'questions':[{'id':str(q)} for q in range(n)]}
                                 for s,n in [('a',3),('b',1)]],
         'stages':['avatar_quality'],'cohort_scope':'selected_videos'}
    summary,errors=summarize(rows,cfg)
    assert not errors and summary['m']['avatar_visual_quality']['value']==50
    rows[0]['metrics']['avatar_visual_quality']['details']['completion_rate']=.5
    summary,errors=summarize(rows,cfg)
    assert not errors and summary['m']['avatar_visual_quality']['value'] is None
    assert summary['m']['avatar_visual_quality']['observed_macro_mean']==50


def test_real_worker_subprocess_and_resume_from_another_directory(tmp_path, monkeypatch):
    video=tmp_path/'tone.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=blue:s=64x64:r=25:d=1',
                    '-f','lavfi','-i','sine=frequency=440:sample_rate=16000:duration=1',
                    '-c:v','libx264','-threads','1','-c:a','aac','-shortest',str(video)],check=True)
    evidence=extract(video,tmp_path/'media',interval=.1,max_frames=20,decode_check=True,include_last_frame=True)
    evidence['transcript']=[{'id':'u0','start':0.,'end':1.,'text':'Synthetic ASR fixture.', 'timing':qwen_asr.TIMING}]
    evidence['asr']={**qwen_asr.configuration(), 'protocol':qwen_asr.VERSION,
                     'alignment_bounds':qwen_asr.ALIGNMENT_BOUNDS, 'audio_sha256':evidence['audio_sha256']}
    save(tmp_path/'media/evidence.json',evidence)
    sample=tmp_path/'sample.json'
    save(sample,{'schema_version':'1.0','id':'test','input':{},'output':{'video':str(video)},
                 'observations':{},'provenance':{'video_sha256':sha256(video)}})
    payload={'stage':'media','sample':str(sample),'evidence':str(tmp_path/'media/evidence.json'),
             'settings':{'asr_language':qwen_asr.language(),'asr_model_path':str(qwen_asr.DEFAULT_ALIGNER),'asr_device':'cpu'}}
    import presentation_bench
    monkeypatch.setenv('PYTHONPATH',str(Path(presentation_bench.__file__).resolve().parent.parent))
    elsewhere=tmp_path/'elsewhere';elsewhere.mkdir();monkeypatch.chdir(elsewhere)
    directory=tmp_path/'step'
    first,cached=execute_step(directory,'video_batch',payload,60)
    assert not cached and Path(first['evidence']).is_file()
    second,cached=execute_step(directory,'video_batch',payload,60)
    assert cached and second==first and len(list(directory.glob('attempt-*')))==1
    Path(first['evidence']).write_text('{}')
    with pytest.raises(ValueError,match='cached stage output changed'):
        execute_step(directory,'video_batch',payload,60)


def test_worker_visual_dispatches_v3_directly(tmp_path, monkeypatch):
    from presentation_bench.visual import evaluate as quality
    from test_visual_quality_v3 import full_observation
    from test_avatar_visual_quality import protocol, rows
    from presentation_bench.common.data import digest
    video=tmp_path/'video.mp4';video.write_bytes(b'video')
    sample=tmp_path/'sample.json'
    save(sample,{'schema_version':'1.0','id':'test','input':{},'output':{'video':str(video)},
                 'observations':{},'provenance':{'video_sha256':sha256(video)}})
    seen=[]
    def measure(video,out,model,url,**kwargs):
        assert 'reference' not in kwargs
        seen.append(quality.VERSION)
        ob=rows(full_observation(True))
        value=load(sample)
        value['observations'][quality.METRIC]=ob
        value['provenance']['avatar_visual_quality_protocol']={**protocol(5),
            'video_sha256':sha256(video),'observations_sha256':digest(ob)}
        save(out/'sample.json',value)
    monkeypatch.setattr(quality,'run',measure)
    actual=worker.run('video_batch',{'stage':'avatar_quality','sample':str(sample),
        'settings':{'avatar_judge':{'name':'judge','base_url':'http://localhost/v1'}}},tmp_path/'worker')
    assert seen==['full_frame_visual_quality_v3']
    assert actual['metrics']['avatar_visual_quality']['value']==25


def test_cancelled_attempt_never_starts_a_process(tmp_path, monkeypatch):
    from presentation_bench import execution
    cancelled=Event();cancelled.set()
    def forbidden(*args,**kwargs):raise AssertionError('must not start')
    monkeypatch.setattr(execution.subprocess,'Popen',forbidden)
    with pytest.raises(KeyboardInterrupt):
        execute_step(tmp_path/'step','video_batch',{},60,cancel_event=cancelled)
    assert load(tmp_path/'step/state.json')['status']=='failed'


@pytest.mark.parametrize('version',['avatar_visual_quality_v1','avatar_visual_quality_v2'])
def test_retired_visual_protocol_is_rejected(version):
    from presentation_bench.visual.evaluate import score_rows
    with pytest.raises(ValueError,match='v3'):
        score_rows([],{'version':version})
