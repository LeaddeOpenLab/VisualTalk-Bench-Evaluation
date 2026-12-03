import json
import pytest

from presentation_bench.pointing.speech import validate_plan, frame_targets
from presentation_bench.pointing.evaluate import segment_frames


def spoken():
    return [{'id':'a','start':1.,'end':2.,'text':'资产总额增速为。'},
            {'id':'b','start':2.5,'end':3.,'text':'2.7%。'},
            {'id':'c','start':4.,'end':5.,'text':'2024年末，57692.7亿元。'}]


def plan():
    return {'segments':[{'kind':'target','utterance_ids':['a','b'],'measurement':'growth',
        'identity':{'metric':'资产总额','series':'2024年末','value':'2.7','unit':'%'},'reason':'增长数据'},
        {'kind':'target','utterance_ids':['c'],'measurement':'amount',
         'identity':{'metric':'资产总额','series':'2024年末','value':'57692.7','unit':'亿元'},'reason':'年末金额'}]}


def test_full_video_plan_preserves_asr_boundaries_and_never_uses_future_year():
    result=validate_plan(plan(),spoken())
    assert result[0]['start']==1. and result[0]['end']==3.
    assert result[0]['identity']['series']=='' and result[0]['rejected_series']=='2024年末'
    assert result[1]['identity']['series']=='2024年末'


def test_grouped_fragments_include_pause_but_do_not_extend_into_next_target():
    result=validate_plan(plan(),spoken())
    frames=[{'id':str(i),'time':t} for i,t in enumerate([.8,1.,2.2,3.5,4.2,5.])]
    targets=frame_targets(result,frames)
    assert targets['2']['status']=='resolved'
    assert targets['3']['status']=='unknown' and targets['5']['status']=='unknown'
    assert [f['id'] for f in segment_frames(result[0],frames)]==['1','2']


def test_all_utterances_are_accounted_for_even_excluded_context():
    value=plan();value['segments'][1]={'kind':'exclude','utterance_ids':['c'],'reason':'过渡'}
    assert validate_plan(value,spoken())[1]['identity']['metric']==''
    value['segments'].pop()
    with pytest.raises(ValueError,match='every ASR utterance'):validate_plan(value,spoken())


def test_value_from_previous_or_next_group_cannot_replace_current_spoken_value():
    value=plan();value['segments'][0]['identity']['value']='57692.7'
    with pytest.raises(ValueError,match='own speech segment'):validate_plan(value,spoken())


def test_wrong_year_in_current_group_is_not_silently_cleared():
    value=plan();value['segments'][1]['identity']['series']='2025年末'
    with pytest.raises(ValueError,match='different spoken years'):validate_plan(value,spoken())


def test_year_context_cannot_become_a_measured_value():
    speech = [{'id':'a', 'text':'2025年，', 'start':0, 'end':1},
              {'id':'b', 'text':'收入2025亿元。', 'start':1, 'end':3}]
    row = {'kind':'target', 'utterance_ids':['a'], 'measurement':'amount',
           'identity':{'metric':'收入', 'series':'2025年', 'value':'2025', 'unit':'亿元'},
           'reason':'年度收入'}
    value = {'segments':[row, {**row, 'utterance_ids':['b']}]}
    with pytest.raises(ValueError, match='a spoken year is context'):
        validate_plan(value, speech)
    # The same numeral remains a legitimate amount when actually spoken as one.
    assert validate_plan({'segments':[{**row, 'utterance_ids':['a','b']}]}, speech)[0]['identity']['value'] == '2025'


def test_retry_sees_all_wrong_numeric_bindings_together():
    value = plan()
    value['segments'][0]['identity']['value'] = '57692.7'
    value['segments'][1]['identity']['value'] = '2.7'
    with pytest.raises(ValueError) as exc:
        validate_plan(value, spoken())
    assert str(exc.value).count('target value must occur') == 2
    assert 'actual_asr' in str(exc.value)


def test_complete_consecutive_groups_can_be_restored_to_evidence_order():
    value = plan()
    value['segments'].reverse()
    result = validate_plan(value, spoken())
    assert [r['utterance_ids'] for r in result] == [['a', 'b'], ['c']]
    assert [r['identity']['value'] for r in result] == ['2.7', '57692.7']


@pytest.mark.parametrize('ids', [['b', 'a'], ['a', 'c'], ['a', 'a']])
def test_sorting_does_not_repair_reversed_nonconsecutive_or_duplicate_ids(ids):
    value = plan()
    value['segments'][0]['utterance_ids'] = ids
    with pytest.raises(ValueError, match='every ASR utterance|uniqueItems'):
        validate_plan(value, spoken())








@pytest.mark.parametrize('target_status', ['located', 'unknown'])
def test_video_entry_runs_only_b_without_hand_models_and_publishes_report(tmp_path,monkeypatch,target_status):
    from PIL import Image
    from presentation_bench.pointing import evaluate as video
    from presentation_bench.common.data import write_json
    source=tmp_path/'video.mp4';source.write_bytes(b'video-fixture')
    hand_model=tmp_path/'missing-hand.task'
    frames=[{'id':f'f{i}','time':t,'sha256':f'frame-{i}'} for i,t in enumerate([0.,1.2,2.2,2.8,4.2,4.8,6.])]
    manifest={'video':str(source),'video_sha256':video.sha256(source),'duration':6.04,
              'source_fps':25,'sampling_hz':5.,'sampling':{'hz':5.},
              'frames':frames,'audio_only_context':spoken()}
    monkeypatch.setattr(video,'prepare_media',lambda *args:manifest)
    speech_calls=[]
    def speech(client,transcript):
        speech_calls.append(transcript)
        return validate_plan(plan(),transcript)
    monkeypatch.setattr(video.pointing_video_speech,'freeze',speech)
    def fixed_targets(*a,**kw):
        return [{'frame_id':f['id'],'status':target_status,'source_size':[100,100],
                 'bar_bbox_pixels':[10,10,60,60]} for f in frames]
    monkeypatch.setattr(video.pointing_grounding,'fixed_targets',fixed_targets)
    monkeypatch.setattr(video.pointing_speech_refine,'refine',lambda client,manifest,plan,out: plan)
    monkeypatch.setattr(video.pointing_binding,'resolve',lambda client,manifest,plan,targets,out: targets)
    calls=[]
    def highlight(client,manifest,base,targets,speech,out):
        calls.append((manifest['window_start'],manifest['window_end_exclusive'],[f['id'] for f in manifest['frames']]))
        out.mkdir(parents=True,exist_ok=True)
        frame=manifest['frames'][0]
        image=out/'highlight.jpg';Image.new('RGB',(100,100),'yellow').save(image)
        write_json(out/'input_manifest.json',{'frames':[{'frame_id':frame['id'],
            'highlighted_path':str(image),'highlighted_sha256':video.sha256(image)}]})
        result={'version':video.B_VERSION,'status':'miss','reason':'stubbed independent observation',
                'evidence':[{'frame_id':frame['id'],'time':frame['time'],'observation':'B evidence fixture'}]}
        write_json(out/'result.json',result)
        write_json(out/'run_status.json',{'status':'complete','result_sha256':video.sha256(out/'result.json')})
        return result
    monkeypatch.setattr(video,'highlight_evaluate',highlight)
    out=tmp_path/'run'
    result=video.run(source,out)
    expected_calls=[(1.,3.,['f1','f2','f3']),(4.,5.,['f4','f5'])] if target_status=='located' else []
    assert speech_calls==[spoken()]
    assert calls==expected_calls
    status='miss' if target_status=='located' else 'unknown'
    assert set(result['summary'])=={'B'} and result['summary']['B'][status]==2
    assert result['observed_frames']==7 and result['computed_branches']==['B']
    assert all('A' not in s and 'T' not in s for s in result['speech_segments'])
    for name in ('landmarks.json','hand_observations.json','frame_scores.json','timing.json'):
        assert not (out/name).exists()
    config=json.loads((out/'config.json').read_text())
    assert 'hand_model_sha256' not in config
    report=json.loads((out/'report_location.json').read_text())['report']
    from pathlib import Path
    html=Path(report).read_text()
    assert 'B 评分' in html and 'A 区域诊断' not in html and 'A/B' not in html
    assert 'target-overlay' in html and 'play-segment' in html
    if target_status=='located':
        assert 'B evidence fixture' in html and 'data:image/jpeg;base64,' in html
    else:
        assert '未确定片段' in html
    # Resuming the current protocol reuses completed B judgments.
    resumed=video.run(source,out,resume=True)
    assert resumed['summary']==result['summary'] and calls==expected_calls
    # An old dual-branch output cannot be silently resumed as a new B-only run.
    write_json(out/'config.json',{**config,'version':'full_video_speech_pointing_v8_object_identity'})
    with pytest.raises(ValueError,match='resume requires identical'):
        video.run(source,out,resume=True)

