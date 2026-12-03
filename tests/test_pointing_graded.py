import json
import pytest

from presentation_bench.pointing import binding as binding
from presentation_bench.pointing import scoring as highlight
from presentation_bench.pointing.identity import select_target
from presentation_bench.worker import pointing_metrics


def test_near_requires_visible_indication_not_uncertainty():
    row = {'status':'near', 'reason':'指向正确柱体旁的空白，略偏离边缘',
           'observed_gestures':['index_point'], 'evidence':[{'frame_id':'f0','observation':'食指略在柱体左侧'}]}
    assert highlight.validate_judgment(row,[{'id':'f0','time':1}])['status']=='near'
    row['observed_gestures']=['unknown']
    with pytest.raises(ValueError,match='observed indicating'):
        highlight.validate_judgment(row,[{'id':'f0','time':1}])


def test_partial_quality_retains_unknown_denominator_and_bounds():
    observation={'version':'graded', 'primary_branch':'B', 'score_weights':highlight.WEIGHTS,
                 'sampling_hz':5, 'speech_segments':[
                     {'B':{'status':status}} for status in ['hit','near','miss','unknown']]}
    metrics=pointing_metrics(observation,{'model':'judge'})
    score=metrics['pointing_accuracy_b']
    assert score['value']==50 and score['n']==4
    assert score['details']['coverage']==.75
    assert score['details']['bounds']==[37.5,62.5]
    assert score['details']['counts']['unknown']==1
    assert set(metrics)=={'pointing_accuracy_b','pointing_rate'}


def test_known_b_score_is_published_with_partial_observation_counts():
    from presentation_bench.reporting import summarize
    observation={'version':'graded','primary_branch':'B','score_weights':highlight.WEIGHTS,
                 'sampling_hz':5,'speech_segments':[{'B':{'status':s}}
                    for s in ['hit','near','unknown']]}
    row={'id':'v','model_id':'m','source_id':'d','question_id':'q','repeat_id':1,
         'metrics':pointing_metrics(observation,{'model':'judge'})}
    summary,errors=summarize([row],{'stages':['pointing'],'videos':[row],
        'sources':[{'id':'d','questions':[{'id':'q'}]}],'cohort_scope':'selected_videos'})
    b=summary['m']['pointing_accuracy_b']
    assert not errors and b['value']==75 and b['observed_macro_mean']==75
    assert b['score_scope']=='known_segments'
    assert b['complete_cases']==0 and b['partial_cases']==1
    assert set(summary['m'])=={'pointing_accuracy_b','pointing_rate'}


def test_unknown_rate_is_reported_without_blocking_known_scores():
    from presentation_bench.reporting import summarize
    def row(identifier,known,unknown):
        observation={'version':'graded','primary_branch':'B','score_weights':highlight.WEIGHTS,
            'sampling_hz':5,'speech_segments':[{'B':{'status':s}}
                for s in ['hit']*known+['unknown']*unknown]}
        return {'id':identifier,'model_id':'m','source_id':'d','question_id':identifier,'repeat_id':1,
                'metrics':pointing_metrics(observation,{'model':'judge'})}
    def summary_metric(rows):
        summary,errors=summarize(rows,{'stages':['pointing'],'videos':rows,
            'sources':[{'id':'d','questions':[{'id':r['id']} for r in rows]}],'cohort_scope':'selected_videos'})
        assert not errors
        return summary['m']['pointing_accuracy_b']
    accepted=row('q1',9,1)
    assert summary_metric([accepted])['value']==100
    assert accepted['metrics']['pointing_accuracy_b']['details']['counts']['unknown']==1
    result=summary_metric([row('q1',1,99)])
    assert result['value']==100
    assert result['pointing_coverage']['unknown_rate']==.99
    assert result['pointing_coverage']['known_segments']==1
    assert result['pointing_coverage']['unknown_segments']==99
    assert 'coverage_gate' not in result
    assert summary_metric([row('q1',0,10)])['value'] is None


def test_near_chunks_do_not_override_wrong_object_evidence():
    chunk=lambda status:dict(status=status,reason=status,observed_gestures=['index_point'],evidence=[])
    assert highlight.combine_chunks([chunk('near'),chunk('unknown')])['status']=='near'
    assert highlight.combine_chunks([chunk('near'),chunk('miss')])['status']=='unknown'
    preparation={**chunk('miss'),'observed_gestures':['non_deictic']}
    assert highlight.combine_chunks([chunk('near'),preparation])['status']=='near'
    assert highlight.combine_chunks([preparation,chunk('hit')])['status']=='hit'






def test_synonyms_preserve_business_and_period_distinctions():
    row={'metric_quote':'消费电器营业收入','series_quote':'2025年第一季度'}
    assert select_target([row],{'metric':'消费电器营收','series':'2025年一季度'},'amount') is row
    assert select_target([row],{'metric':'工业制品营业收入','series':'2025年第一季度'},'amount') is None
    assert not binding.compatible({'metric':'营收','series':'2024年Q1'},'amount',row)
    assert binding.compatible({'metric':'营收','series':'一季度'},'amount',row)
    assert not binding.compatible({'metric':'营收增速','series':'一季度'},'growth',row)


def test_growth_wording_and_duplicate_observations_do_not_create_false_ambiguity():
    row={'metric_quote':'利息净收入同比增减','series_quote':'2025年','bar_bbox_pixels':[100,200,300,230]}
    duplicate={**row,'bar_bbox_pixels':[101,200,300,230]}
    identity={'metric':'利息净收入','series':'2025年'}
    assert select_target([row,duplicate],identity,'growth') is row
    assert select_target([row],identity,'amount') is None
    other={**row,'bar_bbox_pixels':[400,200,600,230]}
    assert select_target([row,other],identity,'growth') is None






def test_binding_cannot_invent_objects_and_program_retains_original_speech():
    tasks=[{'id':'s1','speech_text':'消费电器营业收入1330.55亿元','objects':[{'object_id':'o1','content_role':'body','eligible':True}]}]
    row={'id':'s1','speech_quote':tasks[0]['speech_text'],'object_id':'o1','match_status':'matched','reason':'业务和指标相同'}
    assert binding.validate_bindings({'matches':[row]},tasks)==[row]
    with pytest.raises(ValueError,match='compatible supplied'):
        binding.validate_bindings({'matches':[{**row,'object_id':'other'}]},tasks)
    rebound = binding.validate_bindings({'matches':[{**row,'speech_quote':'1330亿元'}]},tasks)
    assert rebound[0]['speech_quote']==tasks[0]['speech_text']


def test_semantic_binding_uses_audio_and_catalog_without_future_boxes(tmp_path):
    candidate={'metric_quote':'消费电器营业收入','series_quote':'2025年','value_quote':'1330.55','unit_quote':'亿元',
               'evidence':'消费电器行，2025列','reference_time':1.,'reference_frame_id':'f1',
               'bar_bbox_pixels':[1,2,10,20],'content_role':'body','grounding_check':{'status':'confirmed'}}
    future={**candidate,'reference_time':3.,'bar_bbox_pixels':[40,50,60,70]}
    (tmp_path/'page_registry.json').write_text(json.dumps([{'page_id':'p0','bars':[candidate,future]}]))
    frames=[{'id':'f0','time':0.},{'id':'f1','time':1.}]
    identity={'metric':'营业收入','series':'2025年','value':'1330.55','unit':'亿元'}
    plan=[{'id':'s1','kind':'target','start':0.,'end':2.,'measurement':'amount','identity':identity,
           'text':'消费电器营业收入1330.55亿元'}]
    targets=[{'frame_id':f['id'],'status':'unknown','page_id':'p0'} for f in frames]
    class Client:
        def request(self,name,prompt,content,**kwargs):
            task=json.loads(content[0]['text'])['tasks'][0]
            assert not any(k in content[0]['text'] for k in ('hand','gesture','bbox'))
            assert 'id' not in task and task['task_index']==0
            assert '1330.55' not in content[0]['text'] and '2025年' in content[0]['text']
            assert 'value' not in task['speech_identity'] and 'value_quote' not in task['objects'][0]
            return kwargs['validate_response']({'matches':[{'task_index':task['task_index'],'object_id':'p0_o000',
                'speech_quote':task['speech_text'],'match_status':'matched','reason':'原句明确业务为消费电器'}]})
    rows=binding.resolve(Client(),{'frames':frames,'audio_only_context':[]},plan,targets,tmp_path)
    assert rows[0]['status']=='unknown' and rows[1]['status']=='located'
    assert rows[1]['bar_bbox_pixels']==candidate['bar_bbox_pixels']
    assert targets[1]['status']=='unknown'
    assert rows[1]['semantic_binding']['speech_quote']==plan[0]['text']


def test_binding_indices_preserve_original_segment_id_and_reject_missing_tasks():
    tasks=[{'id':'s010__page_001','speech_text':'营业收入','objects':[{'object_id':'o1','content_role':'body','eligible':True}]}]
    row={'task_index':0,'object_id':'o1','match_status':'matched','reason':'原句指标一致'}
    assert binding.validate_indexed_bindings({'matches':[row]},tasks)[0]['id']=='s010__page_001'
    for rows in ([],[row,row],[{**row,'task_index':'0'}],[{**row,'task_index':True}]):
        with pytest.raises(ValueError,match='integer task_index'):
            binding.validate_indexed_bindings({'matches':rows},tasks)


def test_b_evidence_distinguishes_near_and_does_not_convert_rejected_hits_to_misses():
    assert highlight.confirmed_status([{'relation':'adjacent_blank'}])=='near'
    assert highlight.confirmed_status([{'relation':'far'}])=='unknown'
    assert highlight.confirmed_status([{'relation':'on_target'},{'relation':'wrong_object'}])=='unknown'


def test_ctc_split_preserves_audio_text_and_real_times():
    from presentation_bench.pointing.refine import validate_parts
    texts=['二','三','季度分别','3','.','7','亿元','和','3','.','9','亿元']
    tokens=[{'index':i,'source_index':100+i,'text':t,'start':i*.2,'end':(i+1)*.2} for i,t in enumerate(texts)]
    segment={'id':'s010','start':0.,'utterance_ids':['u9']}
    parts=[{'start_token':0,'end_token':7,'kind':'target','measurement':'amount',
            'identity':{'metric':'净利润','series':'第二季度','value':'3.7','unit':'亿元'},'reason':'二季度'},
           {'start_token':7,'end_token':12,'kind':'target','measurement':'amount',
            'identity':{'metric':'净利润','series':'第三季度','value':'3.9','unit':'亿元'},'reason':'三季度'}]
    rows=validate_parts({'parts':parts},tokens,segment,[])
    assert ''.join(r['text'] for r in rows)==''.join(texts)
    assert rows[1]['start']==tokens[7]['start'] and rows[1]['ctc_token_range']==[107,112]
    parts[0]['end_token']=5;parts[1]['start_token']=5
    with pytest.raises(ValueError,match='split a number'):validate_parts({'parts':parts},tokens,segment,[])


def test_explicit_quarter_pair_uses_nearest_audio_metric_and_preserves_numbers():
    from presentation_bench.pointing.refine import enumerated_quarters
    text='二三季度分别录得3.70亿元和3.99亿元，'
    tokens=[{'text':c} for c in text]
    segment={'text':text,'start':10.}
    earlier={'kind':'target','end':9.,'identity':{'metric':'净利润','series':'2025年第一季度'},'measurement':'amount'}
    value=enumerated_quarters(tokens,segment,[earlier])
    assert [p['identity']['series'] for p in value['parts']]==['2025年第二季度','2025年第三季度']
    assert [p['identity']['value'] for p in value['parts']]==['3.70','3.99']
    assert value['parts'][1]['start_token']==text.index('和')
    assert enumerated_quarters(tokens,segment,[]) is None


def test_semantic_page_brackets_do_not_reuse_boxes_across_histogram_missed_cut(monkeypatch):
    from presentation_bench.pointing import identity as pointing_pages
    from presentation_bench.pointing import scenes as pointing_scene
    frames=[{'id':str(i),'time':i*.2} for i in range(11)]
    def compare(client,sampled,base):
        assert [f['id'] for f in sampled]==['0','5','10']
        return ([{'id':'p0','anchor':sampled[0]},{'id':'p1','anchor':sampled[2]}],
                [{'frame_id':f['id'],'page_id':'p0' if i<2 else 'p1'} for i,f in enumerate(sampled)])
    monkeypatch.setattr(pointing_pages,'assign_pages',compare)
    pages,checks,_=pointing_scene.semantic_pages(None,frames,'/')
    assert [c['page_id'] for c in checks]==['p0']*6+[None]*4+['p1']
    assert [f['id'] for f in pages[1]['frames']]==['10']


def test_binding_masks_values_without_rewriting_periods_or_source():
    text='2025年Q2营业收入3.70亿元，同比-12.5%，2024年为30.7亿元。'
    masked=binding.mask_measurements(text)
    assert masked=='2025年Q2营业收入[数值]亿元，同比[数值]%，2024年为[数值]亿元。'
    task={'speech_identity':{'metric':'收入','series':'2025年','value':'3.70'},'speech_text':text,
          'window':[0,1],'preceding_audio':[{'text':'原值30.7亿元'}],
          'objects':[{'object_id':'o1','value_quote':'30.7','metric_quote':'收入','series_quote':'2025年',
                      'evidence':'2025年收入30.7亿元'}]}
    encoded=json.dumps(binding.model_task(task,0),ensure_ascii=False)
    assert not any(v in encoded for v in ('3.70','30.7','12.5'))
    assert task['speech_text']==text and task['objects'][0]['value_quote']=='30.7'


