import importlib
import json
from threading import Barrier, Lock
from pathlib import Path

import pytest


@pytest.fixture
def shared(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('presentation_bench.content.observation')


def unit(tmp_path, count):
    image=tmp_path/'frame.jpg';image.write_bytes(b'fixture-jpeg')
    return {'id':'u0','start':0.,'end':count/2,'text':'Revenue increased to 100.',
            'preceding_speech':[],'silent':False,
            'frames':[{'id':f'f{i}','time':i/2,'path':str(image)} for i in range(count)]}


class Client:
    model='test';endpoint='https://aiplatform.googleapis.com/v1'

    def __init__(self, fail_once=None):
        self.calls=[];self.fail_once=set(fail_once or [])

    def request(self, name, prompt, content, **kw):
        self.calls.append((name,content))
        if name in self.fail_once:
            self.fail_once.remove(name)
            raise ConnectionError('temporary batch failure')
        value={'visual_readable':True,'visual_facts':['Revenue 100'],
               'speech_facts':['Revenue increased to 100.'],
               'alignment':{'applicable':True,'score':2,'reason':'same revenue'}}
        if '_visual_' in name:
            value={k:value[k] for k in ('visual_readable','visual_facts')}
        return kw['validate_response'](value)


@pytest.mark.parametrize('count',[65,100])
def test_old_capacity_failures_retry_without_dropping_frames(shared,tmp_path,count):
    u=unit(tmp_path,count);path=tmp_path/'observations/u0.json'
    shared.save(path,{'unit':u,'status':'failed','error':'utterance exceeds server request capacity'})
    c=Client();r=shared.observe(u,c,tmp_path)
    assert r['status']=='complete'
    assert len(c.calls)==1
    assert sum(x['type']=='image_url' for x in c.calls[0][1])==count
    assert r['observation']['alignment']['frames']==[f['id'] for f in u['frames']]


def test_long_unit_preserves_all_frames_and_one_speech_score(shared,tmp_path):
    u=unit(tmp_path,201);c=Client();r=shared.observe(u,c,tmp_path)
    images=[sum(x['type']=='image_url' for x in content) for name,content in c.calls]
    assert images==[100,100,1,0]
    assert r['status']=='complete'
    assert r['observed_frame_ids']==[f['id'] for f in u['frames']]
    assert len(r['observation']['visual_facts'])==1
    assert r['observation']['visual_facts'][0]['frames']==r['observed_frame_ids']
    payload=json.loads(c.calls[-1][1][0]['text'])
    assert payload['current_speech']==u['text']
    facts=shared.collect_facts([r])
    assert len(facts)==2
    assert all(f['unit_ids']==['u0'] for f in facts)
    reviewed=[{**f,'status':'complete','review_protocol':shared.fact_correctness.VERSION,'review':{'category':'supported'}} for f in facts]
    summary=shared.summarize({'frames':u['frames'],'media':{'duration':u['end']}},[r],reviewed)
    assert summary['speech_visual_alignment']['applicable']==1
    assert summary['speech_visual_alignment']['score']==100


def test_failed_batch_retains_successes_and_resume_only_retries_missing_batch(shared,tmp_path):
    u=unit(tmp_path,201);c=Client(['observe_u0_visual_0001'])
    first=shared.observe(u,c,tmp_path)
    assert first['status']=='partial' and len(first['observed_frame_ids'])==101
    assert first['observation']['alignment']['score'] is None
    facts=shared.collect_facts([first]);assert len(facts)==2
    summary=shared.summarize({'frames':u['frames'],'media':{'duration':u['end']}},[first],
                            [{**f,'status':'complete','review_protocol':shared.fact_correctness.VERSION,'review':{'category':'supported'}} for f in facts])
    assert summary['frames']['observed']==101
    assert summary['fact_accuracy']['modalities']['speech']['status']=='complete'
    before=len(c.calls);second=shared.observe(u,c,tmp_path)
    assert second['status']=='complete' and len(second['observed_frame_ids'])==201
    assert [name for name,_ in c.calls[before:]]==['observe_u0_visual_0001','observe_u0_whole_unit']




def test_parallel_windows_are_bounded_ordered_and_resume_only_failed(shared,tmp_path,monkeypatch):
    monkeypatch.setattr(shared,'OUT',tmp_path)
    units=[{**unit(tmp_path,1),'id':f'u{i}'} for i in range(4)]
    class ParallelClient(Client):
        def __init__(self):
            super().__init__(['observe_u1'])
            self.barrier=Barrier(2);self.lock=Lock();self.active=0;self.peak=0
        def request(self,*args,**kwargs):
            with self.lock:
                self.active+=1;self.peak=max(self.peak,self.active)
            try:
                if self.barrier:self.barrier.wait(timeout=5)
                return super().request(*args,**kwargs)
            finally:
                with self.lock:self.active-=1
    client=ParallelClient()
    first=shared.observe_units(units,client,tmp_path,workers=2)
    assert client.peak==2
    assert [r['unit']['id'] for r in first]==['u0','u1','u2','u3']
    assert [r['status'] for r in first]==['complete','failed','complete','complete']
    client.barrier=None;client.calls=[]
    second=shared.observe_units(units,client,tmp_path,workers=2)
    assert all(r['status']=='complete' for r in second)
    assert [name for name,_ in client.calls]==['observe_u1']
    assert json.loads((tmp_path/'progress.json').read_text())['completed_units']==4


@pytest.mark.parametrize('workers',[0,9,True,1.5])
def test_observation_concurrency_rejects_invalid_limit(shared,tmp_path,workers):
    with pytest.raises(ValueError,match='observation_workers'):
        shared.observe_units([],Client(),tmp_path,workers=workers)
