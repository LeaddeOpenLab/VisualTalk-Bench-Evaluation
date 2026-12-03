import json
from pathlib import Path
import sys

import pytest

from presentation_bench.content import references as answers
from presentation_bench.content import evaluate as scene_content_metrics
from presentation_bench import batch as video_batch
from presentation_bench.content import facts as fc
from presentation_bench.execution import save
from presentation_bench.common.media import sha256
from presentation_bench.content.references import load_reference


def fixture(tmp_path):
    video = tmp_path/'video.mp4'
    video.write_bytes(b'video fixture')
    entry = {'source_id':'source', 'question_id':'q01', 'question':'What is the amount?',
             'standard_answer':'SECRET_STANDARD_EXPECTED_100'}
    bank = tmp_path/'answers.json'
    save(bank, {'version':answers.BANK_VERSION, 'questions':[entry]})
    record = {'source_id':'source', 'question_id':'q01', 'video_sha256':sha256(video)}
    reference = tmp_path/'reference.json'
    save(reference, answers.make_reference(record, entry, bank))
    return entry, bank, record, reference, video






def test_shared_answer_reference_excludes_generated_text_and_wrong_identity(tmp_path):
    entry, bank, record, path, _ = fixture(tmp_path)
    passages, metadata = load_reference(path, record['video_sha256'])
    assert metadata['kind'] == 'standard_answer'
    assert passages[0]['text'] == passages[1]['text']
    assert 'SECRET_STANDARD_EXPECTED_100' in passages[0]['text']
    with pytest.raises(ValueError, match='different question'):
        answers.make_reference(record, {**entry,'question_id':'q02'}, bank)
    value = json.loads(path.read_text())
    value['passages'][1]['text'] += '\ngenerated chart data'
    save(path, value)
    with pytest.raises(ValueError, match='without generated text'):
        load_reference(path, record['video_sha256'])


def test_batch_binds_standard_answer_to_question_without_pdf(tmp_path, monkeypatch):
    entry, _, _, reference, video = fixture(tmp_path)
    raw = {'version':'visualbench_batch_v1','fact_reference_kind':'standard_answer',
           'sources':[{'id':'source','questions':[{'id':'q01','text':entry['question']}]}],
           'videos':[{'model_id':'m','source_id':'source','question_id':'q01','scene_id':'scene-01',
                      'video':str(video),'fact_reference':str(reference)}],
           'stages':['shared_content'], 'content_judge':{'provider':'local','name':'test','base_url':'http://localhost:8008/v1'}}
    monkeypatch.setattr(video_batch,'probe',lambda _: {'duration':1})
    cfg = video_batch.normalize_config(raw,tmp_path)
    _, samples = video_batch.prepare(cfg)
    assert next(iter(samples.values()))['input']['fact_reference']['kind']=='standard_answer'
    value=json.loads(reference.read_text()); value['question_id']='q02'; save(reference,value)
    with pytest.raises(ValueError, match='different source/question'):
        video_batch.prepare(cfg)




@pytest.mark.parametrize('protocol',[fc.VERSION])
def test_standard_answer_flows_only_into_fact_review_and_keeps_modality_scores(tmp_path, monkeypatch, protocol):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from presentation_bench.content import observation as shared
    entry, _, record, reference, video = fixture(tmp_path)
    passages, metadata=load_reference(reference,record['video_sha256'])
    sample={'id':'case','input':{'source_passages':passages,'fact_reference':metadata},
            'output':{'video':str(video)},'provenance':{**record,'source_id':'source','scene_id':'scene-01'}}
    frame=tmp_path/'frame.jpg'; frame.write_bytes(b'frame')
    evidence=tmp_path/'evidence.json'
    save(evidence,{'media':{'duration':.5},'audio':'audio.wav','sampling':{},
        'frames':[{'id':'f0','time':0,'path':str(frame)}],
        'transcript':[{'id':'u0','start':0,'end':.5,'text':'Actual spoken output'}]})
    calls=[]
    class Client:
        model='test'; endpoint='http://localhost'
        def __init__(self,*args,**kwargs): pass
        def request(self,name,prompt,content,**kwargs):
            calls.append(name)
            payload=json.loads(content[0]['text'])
            if name.startswith('observe_'):
                assert entry['standard_answer'] not in json.dumps(content)
                value={'visual_readable':True,'alignment':{'applicable':True,'score':2,'reason':'visible'},
                       'speech_facts':['actual speech fact'],'visual_facts':['actual visual fact']}
            else:
                assert '标准答案' in prompt
                assert payload['references'][0]['text']==passages[0]['text']
                if protocol==fc.VERSION:
                    value={'reviews':[{'id':r['id'],
                         'category':'valid_extension' if r['modality']=='speech' else 'incorrect',
                         'claim_type':'knowledge','refs':[], 'reason':'fixture decision',
                         'error_explanation':'explicit contradiction' if r['modality']=='visual' else ''}
                         for r in payload['claims']]}
                else:
                    value={'reviews':[{'id':r['id'],'supported':r['modality']=='speech',
                         'refs':[payload['references'][0]['id']],'reason':'fixture decision'} for r in payload['claims']]}
            return kwargs['validate_response'](value)
    for name in ('OUT','VERSION','MODEL','ENDPOINT','PROVIDER','MAX_TOKENS','OBSERVE','FACT_REVIEW_PROTOCOL','FACT_REVIEW_WORKERS','OBSERVATION_WORKERS'):
        monkeypatch.setattr(shared,name,getattr(shared,name))
    monkeypatch.setattr(shared,'CompactRecorder',Client)
    monkeypatch.setattr(shared,'report_html',lambda *_:None)
    monkeypatch.setattr(scene_content_metrics,'verify_evidence',lambda *_:None)
    monkeypatch.setattr(scene_content_metrics,'current_evidence',lambda _:True)
    result=scene_content_metrics.run(sample,evidence,{'provider':'local','name':'test','base_url':'http://localhost',
                                     'fact_review_protocol':protocol},tmp_path/'run')
    fact=result['metrics']['speech_fact_accuracy']
    prefix=fc.VERSION
    assert calls[0]=='observe_u0' and set(calls[1:])=={prefix+'_speech_000',prefix+'_visual_000'}
    assert fact['value']==100 and fact['details']['reference_kind']=='standard_answer'
    assert result['metrics']['visual_fact_accuracy']['value']==0
    assert 'fact_accuracy' not in result['metrics']
    assert fact['details']['protocol_version']==(fc.VERSION if protocol==fc.VERSION else scene_content_metrics.STANDARD_ANSWER_VERSION)
    assert result['metrics']['speech_visual_alignment']['value']==100
    policy=json.loads((tmp_path/'run/policy.json').read_text())
    assert policy['reference_kind']=='standard_answer'


def test_separate_fact_scores_keep_independent_denominators_and_unknowns(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from presentation_bench.content import observation as shared
    observations=[{'status':'complete','unit':{'silent':False,'frames':[{'id':'f0'}]},
        'observation':{'visual_readable':False,'alignment':{'applicable':True,'score':1}}}]
    facts=[{'modality':m,'status':'complete','review_protocol':fc.VERSION,'review':{'category':'supported' if v is True else 'incorrect' if v is False else 'uncertain'}} for m,v in
           [('speech',True),('visual',True),('visual',False),('visual',None)]]
    summary=shared.summarize({'frames':[{'id':'f0'}],'media':{'duration':1}},observations,facts)
    metrics=scene_content_metrics.score_summary(summary,{'name':'test'}, {'kind':'standard_answer','version':'v1'})
    speech,visual=metrics['speech_fact_accuracy'],metrics['visual_fact_accuracy']
    assert speech['value']==100 and speech['details']['completion_rate']==1
    assert visual['value']==50 and visual['details']['completion_rate']==0
    assert visual['details']['judged']==2 and visual['details']['unknown']==1
    assert visual['details']['coverage']==2/3
    assert 'score' not in summary['fact_accuracy'] and 'fact_accuracy' not in metrics
    summary=shared.summarize({'frames':[{'id':'f0'}],'media':{'duration':1}},observations,
                            [{'modality':'speech','status':'complete','review_protocol':fc.VERSION,'review':{'category':'incorrect'}}])
    metrics=scene_content_metrics.score_summary(summary,{'name':'test'}, {'kind':'standard_answer','version':'v1'})
    assert metrics['speech_fact_accuracy']['value']==0
    assert metrics['visual_fact_accuracy']['value'] is None
