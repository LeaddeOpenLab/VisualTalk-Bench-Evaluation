import json
from threading import Barrier, Lock

import pytest

from presentation_bench.content import facts as fc
from presentation_bench.content import evaluate as scene_content_metrics


def decision(fid, category='valid_extension'):
    return {'id':fid, 'category':category, 'claim_type':'hypothetical_example',
            'refs':['ref'] if category=='supported' else [],
            'reason':'Check the example step by step.',
            'error_explanation':'The zero-based index is 1, not 2.' if category=='incorrect' else ''}


def facts(n=9):
    return [{'id':f'f{i}', 'text':f'Example {i}', 'modality':'speech', 'unit_ids':['u0']} for i in range(n)]


REFERENCES = [{'id':'ref', 'text':'Sequential checks in an unsorted array.', 'modality':'speech'}]
OBSERVATIONS = [{'unit':{'id':'u0', 'text':'Imagine this example.', 'preceding_speech':[]},
                 'status':'complete', 'observation':{'visual_facts':[]}}]


def test_concurrent_batches_resume_successes_and_recompute_changed_reference(tmp_path):
    class Client:
        model='test'; endpoint='http://localhost'
        def __init__(self):
            self.calls=[]; self.lock=Lock(); self.barrier=Barrier(2); self.fail=True
        def request(self,name,prompt,content,**kw):
            payload=json.loads(content[0]['text'])
            assert payload['context'][0]['actual_speech']=='Imagine this example.'
            with self.lock:self.calls.append(name)
            if self.barrier:self.barrier.wait(timeout=5)
            if name.endswith('_001') and self.fail:raise ConnectionError('proxy unavailable')
            return kw['validate_response']({'reviews':[decision(f['id']) for f in payload['claims']]})
    client=Client()
    first=fc.review_facts(facts(),REFERENCES,client,tmp_path,OBSERVATIONS,workers=2)
    assert [f['id'] for f in first]==[f'f{i}' for i in range(9)]
    assert sum(f['status']=='failed' for f in first)==1
    client.barrier=None; client.fail=False; client.calls=[]
    second=fc.review_facts(facts(),REFERENCES,client,tmp_path,OBSERVATIONS,workers=2)
    assert len(client.calls)==1 and all(f['status']=='complete' for f in second)
    client.calls=[]
    fc.review_facts(facts(),REFERENCES,client,tmp_path,OBSERVATIONS)
    assert client.calls==[]
    fc.review_facts(facts(),[{**REFERENCES[0],'text':'changed reference'}],client,tmp_path,OBSERVATIONS)
    assert len(client.calls)==2


def test_uncertain_and_transport_failure_never_become_errors_or_correct(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from presentation_bench.content import observation as shared
    rows=[{'modality':'speech', 'review_protocol':fc.VERSION, 'status':'complete',
           'review':decision(str(i),category)} for i,category in enumerate(fc.LABELS)]
    rows.append({'modality':'speech','review_protocol':fc.VERSION,'status':'failed','review':{'category':None}})
    observations=[{'status':'complete','unit':{'silent':False,'frames':[{'id':'f0'}]},
                   'observation':{'visual_readable':True,'alignment':{'applicable':True,'score':2}}}]
    summary=shared.summarize({'frames':[{'id':'f0'}],'media':{'duration':1}},observations,rows,
                             fact_review_protocol=fc.VERSION)
    part=summary['fact_accuracy']['modalities']['speech']
    assert part['score']==pytest.approx(200/3)
    assert part['incorrect']==1 and part['correct']==2 and part['judged']==3
    assert part['unknown']==2 and part['failed']==1 and part['coverage']==.6
    metric=scene_content_metrics.score_summary(summary,{'name':'test'}, {'kind':'standard_answer','version':'v1'})['speech_fact_accuracy']
    assert metric['details']['protocol_version']==fc.VERSION
    assert metric['details']['category_counts']==dict.fromkeys(fc.LABELS,1)
    assert metric['details']['formula']==fc.FORMULA
    assert 'supported' not in metric['details']
    assert fc.summarize_rows(rows[-2:])['score'] is None
    with pytest.raises(ValueError,match='mix'):
        shared.summarize({'frames':[{'id':'f0'}],'media':{'duration':1}},observations,
                         [{'modality':'speech','review':{'supported':True}}])


def test_explicit_error_requires_explanation_and_unknown_refs_are_rejected():
    selected=facts(1)
    for row in [{**decision('f0','incorrect'),'error_explanation':''},
                {**decision('f0'),'refs':['invented']},
                {**decision('f0'),'category':'not_supported'},
                {**decision('f0','supported'),'refs':[]}]:
        with pytest.raises(ValueError):fc.validate_reviews({'reviews':[row]},selected,{'ref'})
    for category in fc.LABELS:
        assert fc.validate_reviews({'reviews':[decision('f0',category)]},selected,{'ref'})


def test_schema_retry_does_not_retry_valid_negative(tmp_path,scripted_judge):
    client=scripted_judge([{'reviews':[decision('f0','incorrect')]}])
    value=fc.review_facts(facts(1),REFERENCES,client,tmp_path,OBSERVATIONS)
    assert value[0]['review']['category']=='incorrect' and len(client.sent)==1
    assert '原始语音' in client.sent[0]['messages'][0]['content']


def test_failed_format_is_execution_failure_not_factual_error(tmp_path,scripted_judge):
    client=scripted_judge([{'reviews':[]},{'reviews':[]}])
    value=fc.review_facts(facts(1),REFERENCES,client,tmp_path,OBSERVATIONS)
    summary=fc.summarize_rows(value)
    assert summary['failed']==1 and summary['incorrect']==0 and summary['score'] is None




