"""0.3.1 acceptance cases: synthetic media/assets and deterministic model replies."""
import copy
import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from presentation_bench import batch, execution, inputs, worker
from presentation_bench.common import asr, judge, media, qwen_asr
from presentation_bench.common.data import load, digest, result
from presentation_bench.common.assets import model_assets
from presentation_bench.content import observation, references
from presentation_bench.pointing import scoring, scenes, identity
from test_pipeline import prepare_case
from test_qwen_asr import aligned


@pytest.mark.parametrize('text,expected',[
    ('Revenue rose. Profit fell.', ['Revenue rose. ','Profit fell.']),
    ('It is 3.14 dollars. Next sentence.', ['It is 3.14 dollars. ','Next sentence.']),
    ('Dr. Smith met Mr. Jones in the U.S. office. They spoke.',
     ['Dr. Smith met Mr. Jones in the U.S. office. ','They spoke.']),
    ('Use e.g. a triangle. Then stop.', ['Use e.g. a triangle. ','Then stop.']),
    ('收入增长。利润下降！好吗？', ['收入增长。','利润下降！','好吗？']),
])
def test_01_sentences_preserve_text_and_aligned_boundaries(text, expected):
    timed=qwen_asr.attach_timestamps(text,aligned(text),20)
    rows=qwen_asr.sentence_rows(timed,np.zeros(320000,dtype='<i2'),16000,20)
    assert [r['text'] for r in rows]==expected
    assert ''.join(r['text'] for r in rows)==text
    for r in rows:
        a,b=r['token_range']
        assert [r['start'],r['end']]==[timed['timestamp'][a][0]/1000,timed['timestamp'][b-1][1]/1000]


def test_02_last_of_65_frames_is_sent_to_positive_review(tmp_path):
    Image.new('RGB',(100,80)).save(tmp_path/'frame.png')
    frames=[{'id':f'f{i}','time':i*.2,'path':'frame.png'} for i in range(65)]
    targets=[{'frame_id':f['id'],'status':'located','bar_bbox_pixels':[20,20,80,40]} for f in frames]
    received=[]
    class Client:
        model='mock'
        def request(self,name,prompt,content):
            if name=='positive_evidence_check':
                ids=[json.loads(c['text'])['frame_id'] for c in content if c['type']=='text']
                received.extend(ids)
                assert 'f64' in ids and len(ids)<=5
                return {'frames':[{'frame_id':fid,'gesture':'index_point' if fid=='f64' else 'non_deictic',
                    'relation':'on_target' if fid=='f64' else 'non_deictic','observation':'actual pixels'} for fid in ids]}
            meta=json.loads(content[0]['text']);positive=meta['chunk_index']==1
            return {'status':'hit' if positive else 'not_pointing','reason':'observed',
                    'observed_gestures':['index_point' if positive else 'non_deictic'],
                    'evidence':[{'frame_id':fid,'observation':'actual hand'} for fid in meta['expected_frame_ids'][:5]]}
    value=scoring.evaluate(Client(),{'frames':frames,'source_fps':25,'sampling_hz':5,
        'window_start':0,'window_end_exclusive':13},tmp_path,targets,
        {'status':'resolved','identity':{'metric':'revenue'}},tmp_path/'out')
    assert received and value['status']=='hit' and value['score_unit']=='speech_target_segment'
    assert len(value['chunks'])==2
    positive=next(e for e in value['evidence'] if e['frame_id']=='f64')
    assert (positive['chunk_index'],positive['chunk_status'])==(1,'hit')
    assert scoring.confirmed_status([{'relation':'on_target'},{'relation':'wrong_object'}])=='unknown'
    assert scoring.confirmed_status([{'relation':'on_target'},{'relation':'far'}])=='unknown'


def test_03_brief_a_b_a_cut_constrains_page_reuse(tmp_path,monkeypatch):
    frames=[]
    for i in range(11):
        path=tmp_path/f'f{i}.png'
        Image.new('RGB',(96,64),'white' if i not in (2,3) else 'black').save(path)
        frames.append({'id':f'f{i}','time':i*.2,'path':path.name})
    detection=scenes.detect(frames,tmp_path)
    assert [c['index'] for c in detection['cuts']]==[2,4]
    seen=[]
    def compare(client,sampled,base):
        seen.extend(f['id'] for f in sampled)
        anchors=[{'id':p,'anchor':frames[i]} for p,i in [('A',0),('B',3)]]
        return anchors,[{'frame_id':f['id'],'page_id':'B' if f['id'] in ('f2','f3') else 'A'} for f in sampled]
    monkeypatch.setattr(identity,'assign_pages',compare)
    pages,checks=scenes.assign_pages(frames,tmp_path,client=object())
    assert {'f1','f2','f3','f4','f5'} <= set(seen)
    assert checks[2]['page_id'] is None and checks[4]['page_id'] is None
    assert checks[3]['page_id']=='B' and checks[5]['page_id']=='A'
    assert 'f3' not in {f['id'] for p in pages if p['id']=='A' for f in p['frames']}
    # Even if semantic samples report identical endpoints, detected transition
    # frames cannot inherit the old page box.
    monkeypatch.setattr(identity,'assign_pages',lambda c,fs,b: (
        [{'id':'A','anchor':frames[0]}],[{'frame_id':f['id'],'page_id':'A'} for f in fs]))
    _,checks,_=scenes.semantic_pages(object(),frames,tmp_path,detection)
    assert checks[2]['page_id'] is None and checks[4]['page_id'] is None


def test_04_short_speech_without_sampled_frames_is_reviewed(tmp_path):
    evidence={'frames':[{'id':'f0','time':0},{'id':'f1','time':.5}], 'media':{'duration':1},
              'transcript':[{'id':'u','start':.1,'end':.4,'text':'The amount is five.'}]}
    unit=observation.make_units(evidence)[0]
    assert not unit['frames']
    class Client:
        model='mock';endpoint='https://mock.example/v1'
        def request(self,name,prompt,content,**kwargs):
            assert all(c['type']=='text' for c in content)
            payload=json.loads(content[0]['text'])
            if name.startswith('observe_'):
                assert payload['pictures']==[] and payload['current_speech']==unit['text']
                value={'speech_facts':['The amount is five.'],'visual_facts':[],
                       'visual_readable':False,'alignment':{'applicable':True,'score':None,'reason':'no frame'}}
            else:
                assert payload['claims'][0]['text']=='The amount is five.'
                value={'reviews':[{'id':payload['claims'][0]['id'],'category':'supported',
                    'claim_type':'knowledge','refs':['standard_answer_speech'],'reason':'matches','error_explanation':''}]}
            return kwargs['validate_response'](value)
    record=observation.observe(unit,Client(),tmp_path)
    assert record['status']=='complete'
    ob=record['observation']
    assert ob['visual_evidence_status']=='missing' and ob['alignment']['score'] is None
    facts=observation.collect_facts([record])
    reviewed=observation.review_facts(facts,[{'id':'standard_answer_speech','modality':'speech','text':'The amount is five.'}],
                                    Client(),tmp_path,observations=[record],workers=1)
    assert len(reviewed)==1 and reviewed[0]['review']['category']=='supported'
    summary=observation.summarize(evidence,[record],reviewed)
    assert summary['fact_accuracy']['modalities']['speech']['score']==100
    assert summary['fact_accuracy']['modalities']['visual']['score'] is None
    assert summary['speech_visual_alignment']['score'] is None


def test_05_services_language_and_cache_identity_are_isolated(tmp_path,monkeypatch):
    sent=[]
    def send(req,timeout):
        sent.append(req.full_url)
        return io.StringIO(json.dumps({'choices':[{'message':{'content':'{}'}}]}))
    monkeypatch.setattr(judge,'urlopen',send)
    body={'model':'same-model','messages':[{'role':'system','content':'same prompt'}]}
    cache=tmp_path/'cache'
    a=judge.Recorder(cache,'same-model','https://a.example/v1','test')
    a._send('request',body)
    monkeypatch.setenv('BENCH_EXPERIMENT_REQUEST_CACHE',str(cache))
    b=judge.Recorder(tmp_path/'b','same-model','https://b.example/v1','test')
    b._send('request',body)
    assert len(sent)==2
    same=judge.Recorder(tmp_path/'same','same-model','HTTPS://A.EXAMPLE:443/v1/','test')
    same._send('request',body)
    assert len(sent)==2
    monkeypatch.setenv('BENCH_ASR_LANGUAGE','en')
    same._send('request',body)
    assert len(sent)==3
    path=next((tmp_path/'b').glob('*.json'));saved=load(path)
    saved['identity']['endpoint']='https://a.example/v1';execution.save(path,saved)
    monkeypatch.setenv('BENCH_ASR_LANGUAGE','zh')
    with pytest.raises(ValueError,match='different input'):
        b._send('request',body)


def test_06_pose_replacement_blocks_completed_stage_and_resume(tmp_path,monkeypatch):
    cfg=prepare_case(tmp_path,monkeypatch,['jerk'])
    snapshot,_=batch.prepare(cfg)
    out=tmp_path/'run';out.mkdir();execution.save(out/'experiment.json',snapshot)
    payload={'stage':'jerk','settings':cfg}
    directory=tmp_path/'stage';attempt=directory/'attempt-0001';attempt.mkdir(parents=True)
    execution.save(attempt/'result.json',{'metrics':{'jerk':{'value':123}}})
    fingerprint=digest({'payload':payload,'model_assets':model_assets(cfg,['jerk']),
                        'execution_protocol':'immutable_assets_v2'})
    execution.save(directory/'state.json',{'status':'complete','fingerprint':fingerprint,'attempt':attempt.name,
        'files':{'result.json':media.sha256(attempt/'result.json')}})
    assert execution.execute_step(directory,'video_batch',payload,1)[1]
    Path(cfg['pose']['model_path']).write_bytes(b'pose B at identical path')
    with pytest.raises(ValueError,match='stage inputs changed'):
        execution.execute_step(directory,'video_batch',payload,1)
    with pytest.raises(ValueError,match='new output directory'):
        batch.run(cfg,out,resume=True)
    assert load(attempt/'result.json')['metrics']['jerk']['value']==123


def test_06_aligner_identity_checks_all_files_and_existing_evidence(synthetic_model_assets):
    path=synthetic_model_assets/'aligner'
    ev={'audio_sha256':'audio','transcript':[{'timing':qwen_asr.TIMING}],
        'asr':{**qwen_asr.configuration(path),'protocol':qwen_asr.VERSION,'alignment_bounds':qwen_asr.ALIGNMENT_BOUNDS,
               'audio_sha256':'audio','alignment_identity':qwen_asr.alignment_identity(path)}}
    assert asr.current_evidence(ev,path)
    (path/'tokens.json').write_bytes(b'tokens B')
    assert not asr.current_evidence(ev,path)


def test_06_visual_only_needs_no_pose_or_alignment(tmp_path,monkeypatch):
    cfg=prepare_case(tmp_path,monkeypatch,['avatar_quality'])
    cfg['pose']['model_path']=str(tmp_path/'absent.task')
    cfg['asr_model_path']=str(tmp_path/'absent-aligner')
    snapshot,_=batch.prepare(cfg)
    assert snapshot['model_assets']=={}


@pytest.mark.parametrize('mismatch',['answer','question'])
def test_07_formal_entry_rechecks_question_answer(tmp_path,monkeypatch,mismatch):
    cfg=prepare_case(tmp_path,monkeypatch,['avatar_quality'])
    first=cfg['videos'][0]
    second={**first,'id':'second','model_id':'model-b','fact_reference':str(tmp_path/'second.json')}
    ref=load(first['fact_reference'])
    field='standard_answer' if mismatch=='answer' else 'question'
    ref[field]='different content'
    text='问题：'+ref['question']+'\n标准答案：'+ref['standard_answer']
    for p in ref['passages']:p['text']=text
    execution.save(second['fact_reference'],ref);cfg['videos'].append(second)
    with pytest.raises(ValueError,match='same question and standard answer' if mismatch=='answer' else 'config question differs'):
        batch.run(cfg,tmp_path/'out',dry_run=True)


def test_08_mixed_language_manifest_reaches_workers_and_reports(tmp_path,monkeypatch):
    from presentation_bench.reporting import write_reports,summarize
    cfg=prepare_case(tmp_path,monkeypatch,['avatar_quality'])
    manifest=load(tmp_path/'videos.json')
    manifest['asr_language']='zh'
    manifest['videos'].append({**manifest['videos'][0],'model_id':'model-b','language':'en'})
    execution.save(tmp_path/'mixed.json',manifest)
    config=inputs.prepare(tmp_path/'mixed.json',tmp_path/'mixed','judge','http://localhost/v1')
    cfg=batch.read_config(config)
    assert [r['language'] for r in cfg['videos']]==['zh','en']
    _,samples=batch.prepare(cfg)
    assert {s['language'] for s in samples.values()}=={'zh','en'}
    seen=[]
    def execute(directory,kind,payload,timeout,python):
        seen.append(payload['settings']['asr_language'])
        return {'metrics':{'avatar_visual_quality':result(80,n=1,unit='score_0_to_100',details={'completion_rate':1})}},False
    out=tmp_path/'reports';out.mkdir()
    reports=[batch.evaluate_video(r,cfg,out,execute) for r in cfg['videos']]
    assert seen==['zh','en'] and [r['language'] for r in reports]==seen
    summary,errors=summarize(reports,cfg)
    write_reports(out,{'reports':reports,'summary':summary,'aggregation_errors':errors,'status':'complete'})
    assert [r['language'] for r in load(out/'results.json')['reports']]==seen
    assert [r['language'] for r in csv.DictReader((out/'scores.csv').open())]==seen
    assert ' / en' in (out/'index.html').read_text()
    assert 'lip_sync' not in json.dumps(load(out/'results.json'))


@pytest.mark.parametrize('rotation,shape',[(0,(48,96,3)),(90,(96,48,3)),(270,(96,48,3))])
def test_09_10_non_square_rotation_and_actual_pose_metadata(tmp_path,monkeypatch,rotation,shape):
    from presentation_bench.motion import pose
    video=tmp_path/'original.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=s=96x48:r=10:d=1',
                    '-c:v','libx264','-threads','1',str(video)],check=True)
    rotated=tmp_path/'rotated.mp4'
    # New FFmpeg versions use an input display transform; older versions
    # accept the legacy output metadata spelling.
    help_text=subprocess.run(['ffmpeg','-hide_banner','-h','full'],capture_output=True,text=True,check=True).stdout
    if '-display_rotation' in help_text:
        command=['ffmpeg','-v','error','-display_rotation:v:0',str(rotation),'-i',str(video),'-c','copy',str(rotated)]
    else:
        command=['ffmpeg','-v','error','-i',str(video),'-c','copy','-metadata:s:v:0',f'rotate={rotation}',str(rotated)]
    subprocess.run(command,check=True)
    info=media.probe(rotated)
    assert (info['height'],info['width'],3)==shape
    seen=[]
    class Detector:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def detect_for_video(self,image,timestamp):
            seen.append(image.data.shape)
            return SimpleNamespace(pose_landmarks=[[SimpleNamespace(x=.25,y=.5,z=.1,visibility=1) for _ in range(33)]])
    mock=SimpleNamespace(Image=lambda **kw:SimpleNamespace(**kw),ImageFormat=SimpleNamespace(SRGB='rgb'),
        tasks=SimpleNamespace(BaseOptions=lambda **kw:kw,vision=SimpleNamespace(PoseLandmarkerOptions=lambda **kw:kw,
        RunningMode=SimpleNamespace(VIDEO='video'),PoseLandmarker=SimpleNamespace(create_from_options=lambda _:Detector()))))
    monkeypatch.setitem(sys.modules,'mediapipe',mock)
    import importlib.metadata
    monkeypatch.setattr(importlib.metadata,'version',lambda name:'0.10.35-fixture' if name=='mediapipe' else 'fixture')
    model=tmp_path/'pose.task';model.write_bytes(b'synthetic pose')
    sample={'id':'s','output':{'video':str(rotated)},'provenance':{'video_sha256':media.sha256(rotated)}}
    motion=pose.extract_pose(sample,model,fps=10)['observations']['motion']
    assert seen==[shape]*10
    assert motion['positions'][0][0][1]==pytest.approx(.5*shape[0]/shape[1])
    assert motion['mediapipe_version']=='0.10.35-fixture' and motion['model_sha256']==media.sha256(model)
    assert motion['position_unit']=='image_width'


def test_09_unsupported_rotation_is_rejected(monkeypatch):
    monkeypatch.setattr(media,'run',lambda _:json.dumps({'streams':[{'codec_type':'video','duration':'1',
        'width':96,'height':48,'side_data_list':[{'rotation':45}]}]}))
    with pytest.raises(ValueError,match='unsupported video rotation'):
        media.probe('synthetic.mp4')


def test_11_release_manifest_is_verified_not_rewritten(tmp_path):
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'scripts'))
    import check_release
    for path in check_release.sources():
        target=tmp_path/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    command=[sys.executable,str(tmp_path/'scripts/check_release.py')]
    def run(*args):return subprocess.run([*command,*args],capture_output=True,text=True)
    assert run().returncode!=0
    assert run('--write-manifest').returncode==0
    assert run().returncode==0
    before=(tmp_path/'SOURCE_MANIFEST.json').read_bytes()
    with (tmp_path/'README.md').open('a') as stream:stream.write('\nModified after packing.\n')
    failed=run();assert failed.returncode!=0 and 'SHA-256 mismatch: README.md' in failed.stderr
    assert (tmp_path/'SOURCE_MANIFEST.json').read_bytes()==before
    assert run('--write-manifest').returncode==0 and run().returncode==0
    (tmp_path/'docs/extra.md').write_text('extra public file')
    assert 'unlisted public file' in run().stderr
    (tmp_path/'docs/extra.md').unlink()
    (tmp_path/'presentation_bench/__init__.py').unlink()
    assert run().returncode!=0
