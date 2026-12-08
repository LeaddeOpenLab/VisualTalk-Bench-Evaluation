"""Original Jerk formula, missing-window semantics and public pipeline integration."""
import csv
from pathlib import Path

import pytest

from presentation_bench.common.aggregate import aggregate
from presentation_bench.common.data import load
from presentation_bench.common.media import sha256
from presentation_bench.execution import save
from presentation_bench.motion.scoring import score_sample
from presentation_bench import batch, worker
from test_pipeline import prepare_case


def sample(valid=None, fps=1.):
    return {'observations':{'motion':{
        'fps':fps, 'position_unit':'image_width',
        'positions':[[[i**3, 0., 0.]] for i in range(8)],
        'valid':[True]*8 if valid is None else valid,
        'joints':[11], 'model_sha256':'model', 'min_visibility':.5,
        'coordinate_system':'image_width_normalized_xyz', 'resampling':'ffmpeg_fps_filter'}}}


def test_cubic_coordinate_mean_and_fps_cubed():
    # Third derivative is 6 on x, zero on y/z: mean absolute xyz is 2.
    metric=score_sample(sample())
    assert metric['value']==2 and metric['direction']=='lower'
    assert metric['unit']=='image_width/s^3'
    assert score_sample(sample(fps=2))['value']==16
    assert metric['details']['valid_windows']==5


def test_constant_and_quadratic_motion_have_zero_jerk():
    for power in (0,1,2):
        s=sample()
        s['observations']['motion']['positions']=[[[i**power]*3] for i in range(8)]
        assert score_sample(s)['value']==0


def test_partial_windows_do_not_become_full_video_values_or_bridge_gaps():
    metric=score_sample(sample([True]*4+[False]*4))
    assert metric['value'] is None and metric['status']=='skipped'
    assert metric['details']['observed_value']==2
    assert metric['details']['window_coverage']==.2
    assert metric['details']['valid_frame_fraction']==.5
    separated=score_sample(sample([True]*3+[False]+[True]*3+[False]))
    assert separated['details']['valid_windows']==0
    assert separated['details']['observed_value'] is None
    assert score_sample(sample([False]*8))['details']['observed_value'] is None


@pytest.mark.parametrize('field,value', [('fps',0),('fps',float('nan')),
    ('valid',[True]),('valid',[1]*8),('positions',[[[float('inf'),0,0]]]*8),
    ('positions',[[[0,0]]]*8)])
def test_invalid_pose_observations_rejected(field,value):
    s=sample();s['observations']['motion'][field]=value
    with pytest.raises(ValueError):score_sample(s)


@pytest.mark.parametrize('field,value', [('fps',2),('joints',[12]),('model_sha256','other'),
    ('coordinate_system','world_xyz'),('min_visibility',.8)])
def test_partial_observations_still_enforce_protocol_compatibility(field,value):
    full=score_sample(sample());s=sample([True]*4+[False]*4)
    s['observations']['motion'][field]=value
    partial=score_sample(s)
    with pytest.raises(ValueError,match='Jerk'):
        aggregate([{'metrics':{'jerk':full}},{'metrics':{'jerk':partial}}])


def test_pose_config_and_missing_video_keep_units(tmp_path,monkeypatch):
    cfg=prepare_case(tmp_path,monkeypatch,['jerk'])
    assert cfg['pose']['fps']==15 and cfg['pose']['min_visibility']==.5
    assert Path(cfg['pose']['model_path']).name=='pose_landmarker_lite.task'
    row={**cfg['videos'][0],'generation_status':'missing'}
    report=batch.evaluate_video(row,cfg,tmp_path/'out')
    assert report['metrics']['jerk']['value'] is None
    assert report['metrics']['jerk']['unit']=='image_width/s^3'
    assert report['metrics']['jerk']['direction']=='lower'


def test_worker_extracts_saves_and_reports_partial_jerk(tmp_path,monkeypatch):
    from presentation_bench.motion import evaluate
    cfg=prepare_case(tmp_path,monkeypatch,['jerk'])
    video=Path(cfg['videos'][0]['video'])
    s={'schema_version':'1.0','id':'pose-case','input':{},'output':{'video':str(video)},
       'observations':{},'provenance':{'video_sha256':sha256(video)}}
    source=tmp_path/'sample.json';save(source,s)
    motion=sample([True]*4+[False]*4)['observations']['motion']
    motion['limitations']='test pose observations'
    motion.update(mediapipe_version='0.10.35-fixture',image_width=1280,image_height=720,
                  rotation_degrees=0,orientation='ffmpeg_autorotate_display',extraction_protocol='display_oriented_pose_v2')
    def extract(value,model,fps,visibility):
        assert value['id']=='pose-case' and fps==15 and visibility==.5
        return {'video_sha256':sha256(video),'observations':{'motion':motion}}
    monkeypatch.setattr(evaluate,'extract_pose',extract)
    actual=worker.run('video_batch',{'stage':'jerk','sample':str(source),'settings':cfg},tmp_path/'worker')
    metric=actual['metrics']['jerk']
    assert metric['value'] is None and metric['details']['observed_value']==2
    assert metric['details']['mediapipe_version']=='0.10.35-fixture'
    out=tmp_path/'worker/evaluation'
    assert score_sample(load(out/'sample.json'))['details']['observed_value']==2
    assert 'Observed-window Jerk: 2.000000' in Path(actual['report']).read_text()
    assert load(out/'run_status.json')['status']=='complete'


def test_partial_jerk_is_visible_in_csv_and_html_without_cohort_score(tmp_path,monkeypatch):
    from presentation_bench.reporting import summarize,write_reports
    cfg=prepare_case(tmp_path,monkeypatch,['jerk'])
    row={**cfg['videos'][0],'metrics':{'jerk':score_sample(sample([True]*4+[False]*4))},
         'stages':{'jerk':{'status':'complete'}}}
    summary,errors=summarize([row],cfg)
    assert not errors and summary['model-a']['jerk']['value'] is None
    out=tmp_path/'report';out.mkdir()
    write_reports(out,{'status':'complete','reports':[row],'summary':summary,'aggregation_errors':errors})
    with (out/'scores.csv').open() as stream:record=next(csv.DictReader(stream))
    assert record['value']=='' and record['observed_value']=='2.0'
    assert record['coverage']=='0.2' and record['valid_windows']=='1'
    page=(out/'index.html').read_text()
    assert '局部观察值 2.00 image_width/s^3' in page
