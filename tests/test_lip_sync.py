import copy
import numpy as np
import pytest

from presentation_bench.common.data import digest
from presentation_bench.lip.scoring import DEFAULT_RULES, VERSION, observe_windows, score_rows, score_sample
from presentation_bench.common.aggregate import aggregate


def observations(duration=10., offset=0, still=False, observed=True, speech=True):
    n = round(duration*25)
    d = np.tile(np.full(31, 14.), (n-5, 1))
    d[:, 15-offset] = 8.
    mouth = np.full(n, .1) if still else .1 + .06*np.sin(np.arange(n)/3)
    if not observed:
        mouth[:] = np.nan
    return observe_windows(np.full(n, speech), mouth,
        [{'first_frame': 0, 'distances': d}], duration, DEFAULT_RULES)


def sample(rows, rules=None):
    p = {'version': VERSION, 'rules': copy.deepcopy(rules or DEFAULT_RULES),
         'video_sha256': 'video', 'observations_sha256': digest(rows)}
    return {'schema_version': '1.0', 'id': 'test', 'input': {}, 'intermediate': {},
            'output': {}, 'observations': {'lip_sync': rows},
            'provenance': {'video_sha256': 'video', 'lip_sync_protocol': p}}


def test_aligned_speech_passes_but_missing_edges_remain_in_denominator():
    s = sample(observations())
    metric = score_sample(s)
    assert 95 < metric['value'] < 100
    assert metric['details']['speech_seconds'] == pytest.approx(10)
    assert metric['details']['unassessable_seconds'] > 0


@pytest.mark.parametrize('offset', [-10, 10])
def test_good_best_match_does_not_rescue_large_time_offset(offset):
    rows = observations(offset=offset)
    assert all(r['sync_d'] == pytest.approx(8) for r in rows)
    assert score_sample(sample(rows))['value'] == 0
    assert all('timing_offset' in r['reasons'] for r in rows)


def test_frozen_mouth_fails_even_when_matcher_is_optimistic():
    rows = observations(still=True)
    assert score_sample(sample(rows))['value'] == 0
    assert all('mouth_motion_frozen' in r['reasons'] for r in rows)


def test_silence_never_earns_free_credit():
    s = sample(observations(speech=False))
    assert score_sample(s)['value'] == 0
    assert score_sample(s)['details']['no_speech']


def test_missing_auxiliary_landmarks_do_not_erase_measured_av_matching():
    metric = score_sample(sample(observations(observed=False)))
    assert metric['value'] > 95
    assert metric['details']['failed_seconds'] == 0
    assert metric['details']['mouth_motion_coverage'] == 0


def test_no_face_track_is_unknown_not_known_failure():
    rows = observe_windows(np.ones(250), np.full(250, np.nan), [], 10, DEFAULT_RULES)
    metric = score_sample(sample(rows))
    assert metric['value'] == 0 and metric['details']['failed_seconds'] == 0
    assert metric['details']['unassessable_seconds'] == pytest.approx(10)
    assert metric['details']['score_bounds'] == [0, 100]


def test_concurrent_faces_are_not_selected_by_best_match():
    n = 250
    d = np.tile(np.full(31, 14.), (245, 1)); d[:, 15] = 8
    tracks = [{'first_frame': 0, 'distances': d}]*2
    rows = observe_windows(np.ones(n), .1+.05*np.sin(np.arange(n)), tracks, 10, DEFAULT_RULES)
    assert score_sample(sample(rows))['details']['duration_coverage'] == 0


def test_fractional_tail_and_silence_accounting():
    duration = 7.03; n = int(np.ceil(duration*25))
    speech = np.ones(n, bool); speech[25:50] = False
    d = np.tile(np.full(31, 14.), (n-5, 1)); d[:, 15] = 8
    rows = observe_windows(speech, .1+.05*np.sin(np.arange(n)), [{'first_frame': 0, 'distances': d}], duration, DEFAULT_RULES)
    metric = score_sample(sample(rows))
    assert metric['details']['speech_seconds'] == pytest.approx(duration-1)
    assert rows[0]['start'] == 0 and rows[-1]['end'] == duration


def test_tampered_observations_and_different_rules_rejected():
    s = sample(observations()); changed = copy.deepcopy(s)
    changed['observations']['lip_sync'][0]['offset_ms'] = 400
    with pytest.raises(ValueError, match='changed'):
        score_sample(changed)
    changed['provenance']['lip_sync_protocol']['observations_sha256'] = digest(changed['observations']['lip_sync'])
    with pytest.raises(ValueError, match='verdict'):
        score_sample(changed)
    other = sample(observations()); other['provenance']['lip_sync_protocol']['rules']['name'] = 'other'
    with pytest.raises(ValueError, match='scoring rules'):
        aggregate([{'metrics':{'lip_sync_quality':score_sample(s)}}, {'metrics':{'lip_sync_quality':score_sample(other)}}])






def test_missing_audio_output_is_a_known_zero_not_a_tool_failure(tmp_path):
    import json
    import shutil
    import subprocess
    from presentation_bench.common.media import sha256
    from presentation_bench.lip.evaluate import run
    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg required')
    video = tmp_path/'silent.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=gray:s=192x192:r=25:d=1',
                    '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(video)], check=True)
    s = {'schema_version': '1.0', 'id': 'silent', 'input': {}, 'intermediate': {},
         'output': {'video': str(video)}, 'observations': {}, 'provenance': {'video_sha256': sha256(video)}}
    path = tmp_path/'source.json'; path.write_text(json.dumps(s))
    actual = run(path, tmp_path/'evaluation')
    assert score_sample(actual)['value'] == 0
    assert actual['provenance']['lip_sync_protocol']['known_failure'] == 'missing_output_audio'


def test_cross_batch_cache_recomputes_rules_and_keeps_new_sample_identity(tmp_path, monkeypatch):
    import json
    import shutil
    from presentation_bench.lip import evaluate as runtime
    from presentation_bench.lip import cache as lip_sync_cache
    from presentation_bench.lip import report as lip_sync_report
    from presentation_bench.common.media import sha256
    from presentation_bench.common.data import write_json
    video = tmp_path/'video.mp4'; video.write_bytes(b'video identity')
    source = {'schema_version':'1.0', 'id':'first', 'input':{}, 'intermediate':{},
              'output':{'video':str(video)}, 'observations':{},
              'provenance':{'video_sha256':sha256(video)}}
    path = tmp_path/'source.json'; write_json(path, source)
    monkeypatch.setattr(lip_sync_cache, 'identity', lambda video_sha, *args: {'video_sha256':video_sha})
    monkeypatch.setattr(lip_sync_report, 'render', lambda *args: None)
    calls = []
    def measure(sample_path, output, **settings):
        calls.append(output); output.mkdir()
        speech = np.ones(250, dtype=bool)
        mouth = .1 + .06*np.sin(np.arange(250)/3)
        distances = np.tile(np.full(31, 14.), (245, 1)); distances[:,15] = 8
        for name, data in [('speech',speech),('mouth',mouth),('distances',distances)]:
            np.save(output/(name+'.npy'), data)
        crop = output/'crop.avi'; crop.write_bytes(b'face crop')
        features = {'duration':10., 'tracks':[{'first_frame':0,
            'crop':str(crop), 'crop_sha256':sha256(crop),
            'distances_file':str(output/'distances.npy'), 'distances_sha256':sha256(output/'distances.npy')}],
            'speech_sha256':sha256(output/'speech.npy'), 'mouth_sha256':sha256(output/'mouth.npy'),
            'syncnet_model_sha256':'syncnet', 'face_model_sha256':'face', 'vad_model_sha256':'vad'}
        write_json(output/'features.json', features)
        write_json(output/'source_sample.json', json.loads(sample_path.read_text()))
        return runtime.finish(output, settings['rules'] or DEFAULT_RULES)
    monkeypatch.setattr(runtime, '_measure', measure)
    first = runtime.run(path, tmp_path/'first', repo=tmp_path, cache_dir=tmp_path/'cache')
    assert score_sample(first)['value'] > 95
    shutil.rmtree(tmp_path/'first')  # Cache must not depend on the old output directory.
    source['id'] = 'second'; write_json(path, source)
    rules = {**DEFAULT_RULES, 'min_sync_c':30.}
    second = runtime.run(path, tmp_path/'second', repo=tmp_path, rules=rules, cache_dir=tmp_path/'cache')
    assert second['id'] == 'second'
    assert score_sample(second)['value'] == 0
    assert len(calls) == 1
    assert json.loads((tmp_path/'second/performance.json').read_text())['cache_hit']


def test_feature_cache_changes_with_video_and_model_weights(tmp_path):
    from presentation_bench.lip.cache import identity
    names = ['data/syncnet_v2.model', 'detectors/s3fd/weights/sfd_face.pth',
             'run_pipeline.py', 'SyncNetInstance.py', 'SyncNetModel.py', 'face.task', 'vad.onnx']
    for name in names:
        p = tmp_path/name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'weights')
    args = (tmp_path, tmp_path/'face.task', tmp_path/'vad.onnx', 'cuda:0')
    first = identity('video-one', *args)
    assert identity('video-two', *args) != first
    (tmp_path/'data/syncnet_v2.model').write_bytes(b'updated weights')
    assert identity('video-one', *args) != first
