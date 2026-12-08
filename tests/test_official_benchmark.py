"""Official roster and external submissions; all model replies are simulated."""
import copy
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
from presentation_bench import batch, execution, worker
from presentation_bench.common import qwen_asr
from presentation_bench.common.data import load,result
from presentation_bench.common.media import sha256
from presentation_bench.benchmark import dataset, submission, runner, report, protocol
from presentation_bench.benchmark.cli import main

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def suite():return dataset.load_suite(ROOT/'examples/official-mini')


@pytest.fixture
def submitted(tmp_path,suite,monkeypatch):
    video=tmp_path/'arbitrary video name.MP4';video.write_bytes(b'fake video only in unit tests')
    monkeypatch.setattr(submission,'probe',lambda p:{'duration':1,'audio_present':True})
    monkeypatch.setattr(submission,'run',lambda *a:'')
    monkeypatch.setattr(batch,'probe',lambda p:{'duration':1})
    rows=[{'model_id':'agent','case_id':c['case_id'],'scene_id':s['scene_id'],'video':video.name}
          for c in suite['cases'] for s in c['scenes']]
    path=tmp_path/'submission.jsonl';dataset.write_jsonl(path,rows)
    return path,rows


def test_real_official100_roster_and_input_oracle_separation():
    s=dataset.load_suite(ROOT/'benchmark/v1/official-100')
    assert s['manifest']['counts']=={'requests':100,'scenes':140,'domains':{'finance':20,'education_zh':40,'education_en':40}}
    assert len(s['oracles'])==100 and len({c['case_id'] for c in s['cases']})==100
    assert all('standard_answer' not in c and 'narration' not in c and 'bbox' not in json.dumps(c) for c in s['cases'])
    assert all(set(scene)=={'scene_id','ordinal'} for c in s['cases'] for scene in c['scenes'])
    assert all(o['human_verified'] is False for o in s['oracles'].values())
    assert list(s['protocol']['dimensions'])==list(protocol.DIMENSIONS)
    assert s['protocol']['stages']==worker.DEFAULT_STAGES and 'lip_sync' not in json.dumps(s['protocol'])


def test_complete_140_video_submission_maps_to_100_requests(tmp_path,monkeypatch):
    s=dataset.load_suite(ROOT/'benchmark/v1/official-100',verify_assets=False)
    video=tmp_path/'same-synthetic.mp4';video.write_bytes(b'test')
    monkeypatch.setattr(submission,'probe',lambda p:{'duration':1})
    monkeypatch.setattr(submission,'run',lambda *a:'')
    path=tmp_path/'submit.jsonl'
    dataset.write_jsonl(path,[{'model_id':'m','case_id':c['case_id'],'scene_id':scene['scene_id'],'video':video.name}
                              for c in s['cases'] for scene in c['scenes']])
    v=submission.validate(s,path)
    assert v['status']=='passed' and v['valid_scenes']==140 and not v['missing']
    assert len({r['case_id'] for r in v['rows']})==100


@pytest.mark.parametrize('mutation',['duplicate','unknown_case','unknown_scene','bad_repeat','answer_in_submission'])
def test_submission_identity_errors(suite,submitted,mutation):
    path,rows=submitted
    if mutation=='duplicate':rows.append(rows[0])
    elif mutation=='unknown_case':rows[0]['case_id']='invented'
    elif mutation=='unknown_scene':rows[0]['scene_id']='invented'
    elif mutation=='bad_repeat':rows[0]['repeat_id']=True
    else:rows[0]['standard_answer']='do not accept user-supplied oracle'
    dataset.write_jsonl(path,rows)
    with pytest.raises(ValueError):submission.validate(suite,path)


def test_relative_paths_auto_language_and_overrides(suite,submitted,tmp_path,monkeypatch):
    path,rows=submitted;monkeypatch.chdir(tmp_path.parent)
    rows[1]['language']='en';dataset.write_jsonl(path,rows)
    v=submission.validate(suite,path)
    assert v['status']=='passed' and Path(v['rows'][0]['video']).parent==path.parent
    assert v['rows'][0]['language']=='auto' and v['rows'][1]['language']=='en'
    assert all(r['language']=='zh' for r in submission.validate(suite,path,language='zh')['rows'])


def test_explicit_dataset_environment_overrides_checkout(tmp_path,monkeypatch):
    root=tmp_path/'data/v1/official-100';root.mkdir(parents=True)
    (root/'manifest.json').write_text('{}')
    monkeypatch.chdir(ROOT);monkeypatch.setenv('VISUALTALKBENCH_DATA',str(root.parents[1]))
    assert dataset.resolve_suite()==root


def test_model_repeat_coverage_keeps_missing_scenes(suite,submitted):
    path,rows=submitted
    rows.append({**rows[0],'model_id':'second','repeat_id':2})
    dataset.write_jsonl(path,rows)
    v=submission.validate(suite,path,allow_partial=True,default_language='en')
    assert v['expected_scenes']==15 and v['submitted_scenes']==6
    assert len(v['missing'])==9 and all(r['language']=='en' for r in v['missing'])
    assert submission.validate(suite,path)['status']=='failed'



def test_models_with_different_repeat_counts_are_independent(suite,submitted,tmp_path):
    """One full repeat for A and two for B must not create phantom A repeat 2."""
    path,rows=submitted
    rows=[{**r,'model_id':model,'repeat_id':repeat}
          for model,count in [('agent-a',1),('agent-b',2)]
          for repeat in range(1,count+1) for r in rows]
    dataset.write_jsonl(path,rows)
    validation=submission.validate(suite,path)
    assert validation['status']=='passed'
    assert validation['expected_scenes']==15
    assert validation['submitted_scenes']==15
    assert validation['valid_scenes']==15
    assert validation['missing']==[]
    assert len([r for r in validation['rows'] if r['model_id']=='agent-a'])==5
    assert len([r for r in validation['rows'] if r['model_id']=='agent-b'])==10

    # The same per-model denominator must also reach the final metric summary.
    from presentation_bench.reporting import summarize
    cfg=runner.build_config(suite,validation,tmp_path/'run',runner.settings())
    reports=[]
    for row in cfg['videos']:
        metrics={name:result(100,n=1,
                     unit='image_width/s^3' if name=='jerk' else 'score_0_to_100',
                     direction='lower' if name=='jerk' else 'higher',
                     details={'completion_rate':1})
                 for names in worker.STAGES.values() for name in names}
        reports.append({**row,'metrics':metrics})
    summary,errors=summarize(reports,cfg)
    assert errors==[]
    assert summary['agent-a']['avatar_visual_quality']['expected_cases']==5
    assert summary['agent-b']['avatar_visual_quality']['expected_cases']==10
    assert summary['agent-a']['avatar_visual_quality']['value']==100
    assert summary['agent-b']['avatar_visual_quality']['value']==100


def test_official100_mixed_model_repeat_coverage_is_420_not_560(tmp_path,monkeypatch):
    """140 scenes for A plus 280 for B are 420 valid submitted scenes."""
    suite=dataset.load_suite(ROOT/'benchmark/v1/official-100',verify_assets=False)
    video=tmp_path/'synthetic.mp4';video.write_bytes(b'fake test media')
    monkeypatch.setattr(submission,'probe',lambda _: {'duration':1,'audio_present':True})
    monkeypatch.setattr(submission,'run',lambda *a:'')
    rows=[{'model_id':model,'case_id':c['case_id'],'scene_id':scene['scene_id'],
           'repeat_id':repeat,'video':video.name}
          for model,count in [('agent-a',1),('agent-b',2)]
          for repeat in range(1,count+1)
          for c in suite['cases'] for scene in c['scenes']]
    validation=submission.validate_rows(suite,rows,tmp_path/'submission.jsonl')
    assert validation['status']=='passed'
    assert validation['submitted_scenes']==420
    assert validation['expected_scenes']==420
    assert validation['valid_scenes']==420
    assert validation['missing']==[]


def test_absent_scenes_partial_and_invalid_files_are_distinct(suite,submitted):
    path,rows=submitted;dataset.write_jsonl(path,rows[:1])
    assert submission.validate(suite,path)['status']=='failed'
    v=submission.validate(suite,path,allow_partial=True)
    assert v['status']=='passed' and len(v['missing'])==4 and len(v['rows'])==5
    rows[0]['video']='missing.mp4';dataset.write_jsonl(path,rows[:1])
    v=submission.validate(suite,path,allow_partial=True)
    assert v['status']=='failed' and len(v['invalid'])==1


def test_corrupt_video_decoding_is_not_accepted(suite,tmp_path):
    path=tmp_path/'bad.mp4';path.write_bytes(b'not mp4')
    submit=tmp_path/'submit.jsonl';c=suite['cases'][0]
    dataset.write_jsonl(submit,[{'case_id':c['case_id'],'scene_id':c['scenes'][0]['scene_id'],'model_id':'m','video':path.name}])
    v=submission.validate(suite,submit,allow_partial=True)
    assert v['status']=='failed' and v['rows'][0]['generation_status']=='failed'


def test_config_automatically_binds_oracles_and_all_existing_stages(suite,submitted,tmp_path):
    path,_=submitted;v=submission.validate(suite,path)
    cfg=runner.build_config(suite,v,tmp_path/'run',runner.settings())
    assert cfg['stages']==worker.DEFAULT_STAGES
    assert all(r['language']=='auto' for r in cfg['videos'])
    assert len(cfg['videos'])==5 and len(cfg['sources'])==3
    for row in cfg['videos']:
        ref=load(row['fact_reference'])
        case=next(c for c in suite['cases'] if c['source_id']==row['source_id'])
        assert ref['standard_answer']==suite['oracles'][case['case_id']]['standard_answer']
        assert ref['video_sha256']==sha256(row['video'])


def test_auto_asr_omits_language_hint_and_cache_identity_keeps_auto(monkeypatch,tmp_path):
    import numpy as np
    monkeypatch.setenv('BENCH_ASR_LANGUAGE','auto');monkeypatch.setenv('DASHSCOPE_API_KEY','test')
    seen=[]
    def send(req,timeout):
        seen.append(json.loads(req.data));return io.StringIO(json.dumps({'choices':[{'message':{'content':'Hello 世界。'}}]}))
    monkeypatch.setattr(qwen_asr,'build_opener',lambda _:SimpleNamespace(open=send))
    monkeypatch.setattr(qwen_asr,'CACHE',tmp_path)
    value=qwen_asr.transcribe_pcm(np.zeros(16000,dtype='<i2'))
    assert 'language' not in seen[0]['asr_options'] and value['identity']['language']=='auto'
    monkeypatch.setenv('BENCH_ASR_LANGUAGE','en')
    forced=qwen_asr.transcribe_pcm(np.zeros(16000,dtype='<i2'))
    assert seen[1]['asr_options']['language']=='en' and forced['cache_path']!=value['cache_path']


def test_dotenv_load_is_literal_and_existing_env_wins(tmp_path,monkeypatch):
    monkeypatch.setenv('BENCH_JUDGE_MODEL','existing')
    env=tmp_path/'.env';env.write_text('BENCH_JUDGE_MODEL=file\nBENCH_TEST_LITERAL="$(do-not-execute)"\n')
    monkeypatch.delenv('BENCH_TEST_LITERAL',raising=False)
    runner.load_env(env)
    assert runner.os.environ['BENCH_JUDGE_MODEL']=='existing'
    assert runner.os.environ['BENCH_TEST_LITERAL']=='$(do-not-execute)'


@pytest.mark.parametrize('kind',['missing_oracle','duplicate_case','leaked_oracle','leaked_scene_answer','protocol_change','asset_change'])
def test_dataset_integrity_errors(tmp_path,kind):
    root=tmp_path/'suite';shutil.copytree(ROOT/'examples/official-mini',root)
    if kind=='asset_change':
        asset=load(root/'manifest.json')['assets'][0];(root/asset['path']).write_bytes(b'changed')
    elif kind=='protocol_change':
        p=load(root/'protocol.yaml');p['pointing_weights']['near']=.75;execution.save(root/'protocol.yaml',p)
    elif kind=='missing_oracle':dataset.write_jsonl(root/'oracles.jsonl',dataset.jsonl(root/'oracles.jsonl')[:-1])
    else:
        cases=dataset.jsonl(root/'cases.jsonl')
        if kind=='duplicate_case':cases.append(cases[0])
        elif kind=='leaked_scene_answer':cases[0]['scenes'][0]['title']='Revenue is 4564 billion'
        else:cases[0]['standard_answer']='leak'
        dataset.write_jsonl(root/'cases.jsonl',cases)
    m=load(root/'manifest.json')
    for n in m['files']:m['files'][n]=sha256(root/n)
    execution.save(root/'manifest.json',m)
    with pytest.raises(ValueError):dataset.load_suite(root)


def test_asset_download_checks_hash(tmp_path,monkeypatch):
    root=tmp_path/'suite';shutil.copytree(ROOT/'examples/official-mini',root)
    m=load(root/'manifest.json');asset=m['assets'][0];p=root/asset['path'];data=p.read_bytes();p.unlink()
    monkeypatch.setattr(dataset,'urlopen',lambda *a,**kw:io.BytesIO(b'wrong data'))
    with pytest.raises(ValueError,match='checksum'):dataset.download_assets(root,'https://example.test/release/')
    assert not p.exists()
    monkeypatch.setattr(dataset,'urlopen',lambda *a,**kw:io.BytesIO(data))
    assert dataset.download_assets(root,'https://example.test/release/')['downloaded_assets']==1


def test_scene_request_domain_aggregation_preserves_source_weighting(suite,submitted,tmp_path):
    path,_=submitted;v=submission.validate(suite,path);out=tmp_path/'out'
    cfg=runner.build_config(suite,v,out,runner.settings());reports=[]
    for row in cfg['videos']:
        c=next(c for c in suite['cases'] if c['source_id']==row['source_id'])
        score=100 if c['domain']=='finance' else 0
        metrics={n:result(score,n=1,unit='image_width/s^3' if n=='jerk' else 'score_0_to_100',
            direction='lower' if n=='jerk' else 'higher',details={'completion_rate':1}) for names in worker.STAGES.values() for n in names}
        reports.append({**row,'metrics':metrics,'stages':{s:{'status':'complete'} for s in worker.STAGES}})
    from presentation_bench.reporting import summarize
    summary,errors=summarize(reports,cfg)
    execution.save(out/'evaluation/results.json',{'reports':reports,'summary':summary,'aggregation_errors':errors,'status':'complete'})
    s=report.write_reports(out,suite,v,cfg,'real')
    assert s['models']['agent']['avatar_visual_quality']['value']==pytest.approx(100/3)
    assert s['domains']['finance']['agent']['avatar_visual_quality']['value']==100
    assert len(s['requests'])==3 and s['coverage']['agent']['expected_scenes']==5
    assert s['coverage']['agent']['evaluated_requests']==3
    assert len(dataset.jsonl(out/'scores.jsonl'))==5
    assert report.metric_status('speech_visual_alignment',result(details={'not_applicable':2}),{'shared_content':{'status':'complete'}})=='not_applicable'
    assert report.metric_status('jerk',result(),{'jerk':{'status':'failed'}})=='failed'
    assert report.metric_status('jerk',result(),{'jerk':{'status':'missing_input'}})=='missing_input'


def test_full_validation_failure_is_reported_without_scoring(suite,submitted,tmp_path):
    path,rows=submitted;dataset.write_jsonl(path,rows[:1]);out=tmp_path/'blocked'
    with pytest.raises(ValueError,match='incomplete'):runner.evaluate(suite,path,out,runner.settings())
    assert load(out/'run_status.json')['status']=='validation_failed'
    assert len(load(out/'summary.json')['missing'])==4 and (out/'index.html').is_file()
    assert not (out/'evaluation').exists()


def test_partial_mock_resume_and_changed_submission_rejected(suite,submitted,tmp_path):
    path,rows=submitted;dataset.write_jsonl(path,rows[:1]);out=tmp_path/'run';cfg=runner.settings()
    first=runner.evaluate(suite,path,out,cfg,allow_partial=True,mock=True)
    assert first['mode']=='mock' and first['coverage']['agent']['submitted_scenes']==1
    assert first['coverage']['agent']['evaluated_requests']==0
    second=runner.evaluate(suite,path,out,cfg,allow_partial=True,mock=True,resume=True)
    assert second['mode']=='mock'
    dataset.write_jsonl(path,rows)
    with pytest.raises(ValueError,match='new run directory'):runner.evaluate(suite,path,out,cfg,mock=True,resume=True)


def test_retryable_api_failure_is_not_cached_as_complete(tmp_path,monkeypatch):
    calls=[]
    class Process:
        pid=123
        def __init__(self,args,**kwargs):
            calls.append(args);folder=Path(args[-1])
            execution.save(folder/'result.json',{'metrics':{},'retryable_failure':len(calls)==1})
        def wait(self,**kw):return 0
    monkeypatch.setattr(execution.subprocess,'Popen',Process)
    out=tmp_path/'stage'
    assert execution.execute_step(out,'video_batch',{},1)[0]['retryable_failure']
    assert load(out/'state.json')['status']=='failed'
    assert not execution.execute_step(out,'video_batch',{},1)[1]
    assert execution.execute_step(out,'video_batch',{},1)[1]
    assert len(calls)==2 and (out/'attempt-0001/result.json').exists()


@pytest.mark.parametrize('failures,retries,attempts,remaining', [(2,3,3,0), (99,3,4,1), (99,0,1,1)])
def test_automatic_stage_retries_reuse_completed_workers(
        suite,submitted,tmp_path,monkeypatch,synthetic_model_assets,failures,retries,attempts,remaining):
    path,rows=submitted
    dataset.write_jsonl(path,rows[:1])
    cfg=runner.settings()
    cfg['asr_model_path']=str(synthetic_model_assets/'aligner')
    cfg['pose']['model_path']=str(synthetic_model_assets/'pose_landmarker_lite.task')
    calls={}; delays=[]
    monkeypatch.setattr(runner.time,'sleep',delays.append)
    monkeypatch.setattr('presentation_bench.common.asr.current_evidence',lambda *a:True)

    class Process:
        pid=123
        def __init__(self,args,**kwargs):
            folder=Path(args[-1]); payload=load(folder/'payload.json'); stage=payload['stage']
            calls[stage]=calls.get(stage,0)+1
            self.code=int(stage=='pointing' and calls[stage]<=failures)
            if self.code:return
            if stage=='media':
                execution.save(folder/'evidence.json',{})
                value={'evidence':str(folder/'evidence.json'),'metrics':{}}
            else:
                value={'metrics':{name:result(80,n=1,
                    unit='image_width/s^3' if name=='jerk' else 'score_0_to_100',
                    direction='lower' if name=='jerk' else 'higher',
                    details={'completion_rate':1}) for name in worker.STAGES[stage]}}
            execution.save(folder/'result.json',value)
        def wait(self,**kwargs):return self.code

    monkeypatch.setattr(execution.subprocess,'Popen',Process)
    out=tmp_path/'automatic'
    status=runner.evaluate(suite,path,out,cfg,allow_partial=True,stage_retries=retries)
    assert status['failed_stages']==remaining
    assert (status['status']=='failed')==bool(remaining)
    assert calls=={'media':1,'shared_content':1,'pointing':attempts,'jerk':1,'avatar_quality':1}
    assert status['cached_stages']==(4 if attempts>1 else 0)
    assert delays==[5,10,20][:attempts-1]
    history=status['automatic_retries']
    assert history['limit']==retries and history['used']==attempts-1
    assert [a['failed_stages'] for a in history['attempts']]==[1]*(attempts-1)+[remaining]
    assert load(out/'run_status.json')==status
    stage=next((out/'evaluation/videos').glob('*/pointing'))
    assert len(list(stage.glob('attempt-*')))==attempts
    assert load(stage/'state.json')['status']==('failed' if remaining else 'complete')


def test_automatic_stage_retries_do_not_restart_interrupted_process(suite,submitted,tmp_path,monkeypatch):
    calls=[]
    def interrupted(*args,**kwargs):
        calls.append(kwargs)
        raise KeyboardInterrupt()
    monkeypatch.setattr(runner.batch,'run',interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.evaluate(suite,submitted[0],tmp_path/'interrupted',runner.settings(),mock=True)
    assert len(calls)==1


def test_cpu_cli_smoke_and_original_commands(tmp_path):
    env=runner.os.environ.copy();env['PYTHONPATH']=str(ROOT)
    done=subprocess.run([sys.executable,'-m','presentation_bench.benchmark.cli','smoke',
        '--output',str(tmp_path/'smoke')],cwd=ROOT,capture_output=True,text=True,env=env)
    assert done.returncode==0,done.stdout+done.stderr
    out=tmp_path/'smoke/results';s=load(out/'summary.json')
    assert s['mode']=='mock' and len(s['requests'])==3 and 'No ASR' in (out/'index.html').read_text()
    rows=dataset.jsonl(out/'scores.jsonl')
    assert len(rows)==5 and all(m['value'] is None for r in rows for m in r['metrics'].values())
    assert all(set(r['stages'])=={'media',*worker.STAGES} for r in rows)
    for module in ('presentation_bench','presentation_bench.inputs','presentation_bench.benchmark.cli'):
        help_run=subprocess.run([sys.executable,'-S','-m',module,'--help'],capture_output=True,text=True,env=env)
        assert help_run.returncode==0,help_run.stderr


def test_protocol_metadata_needs_no_optional_model_or_image_packages():
    done=subprocess.run([sys.executable,'-S','-c',
        'from presentation_bench.benchmark.protocol import current; assert len(current()["dimensions"]) == 5'],
        cwd=ROOT,capture_output=True,text=True)
    assert done.returncode==0,done.stderr
