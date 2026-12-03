import copy
import json
import shutil
import subprocess

import pytest

from presentation_bench.visual import evaluate as q
from presentation_bench.visual import protocol as v3
from presentation_bench.common.aggregate import aggregate
from test_avatar_visual_quality import observation, protocol, rows


def full_observation(duplicate=False):
    ob = observation(**({'rendering_glitches': 'major'} if duplicate else {}))
    if duplicate:
        ob['checks']['rendering_glitches']['evidence'][0]['defect_kind'] = 'ghost_presenter'
    ob['scope_checks'] = {s: {'status': 'checked', 'reason': '检查了可见区域', 'frame_ids': ['f0']} for s in v3.SCOPES}
    ob['presenter_duplication'] = {'status': 'present' if duplicate else 'absent', 'reason': '画面证据', 'frame_ids': ['f0']}
    return ob


def test_ghost_presenter_is_severe_and_not_double_counted():
    ob = full_observation(True)
    v3.validate_scope(q.validate_observation(ob, ['f0']), ['f0'])
    metric = q.score_rows(rows(ob), {**protocol(5), 'version': v3.VERSION})
    assert metric['value'] == 25
    assert metric['details']['reference_mode'] == 'none'
    assert metric['details']['scope_check_counts']['charts_text']['checked'] == 1
    ob['checks']['rendering_glitches']['severity'] = 'minor'
    ob['checks']['rendering_glitches']['evidence'][0]['severity'] = 'minor'
    with pytest.raises(ValueError, match='requires major'):
        v3.validate_scope(ob, ['f0'])


def test_cannot_silently_skip_chart_inspection():
    ob = full_observation()
    del ob['scope_checks']['charts_text']
    with pytest.raises(ValueError, match='charts_text'):
        q.score_rows(rows(ob), {**protocol(5), 'version': v3.VERSION})


def test_v3_and_legacy_results_cannot_be_aggregated():
    old = q.score_rows(rows(observation()), protocol(5))
    old['details']['protocol_version'] = 'retired_protocol'
    new = q.score_rows(rows(full_observation()), {**protocol(5), 'version': v3.VERSION})
    with pytest.raises(ValueError, match='protocols/sampling'):
        aggregate([{'metrics': {q.METRIC: old}}, {'metrics': {q.METRIC: new}}])


def test_v3_never_loads_opening_or_implicit_reference(tmp_path, monkeypatch):
    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg unavailable')
    from presentation_bench.common.judge import Recorder
    folder = tmp_path/'ground_truth'/'question-01'
    folder.mkdir(parents=True)
    (folder.parent/'avatar.png').write_bytes(b'must not be read')
    video = folder/'video.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:s=64x64:r=4',
                    '-t', '1', '-c:v', 'libx264', '-threads', '1', str(video)], check=True)
    monkeypatch.setenv('ARK_API_KEY', 'test-only')
    def judge(self, name, prompt, content, *, validate_response):
        metadata = json.loads(content[0]['text'])
        assert prompt == v3.PROMPT
        assert len([x for x in content if x['type'] == 'image_url']) == len(metadata['frames'])
        ob = full_observation(True)
        fid = metadata['frames'][0]['id']
        for c in ob['checks'].values():
            for e in c['evidence']:
                e['frame_ids'] = [fid]
        for c in list(ob['scope_checks'].values()) + [ob['presenter_duplication']]:
            c['frame_ids'] = [fid]
        return validate_response(ob)
    monkeypatch.setattr(Recorder, 'request', judge)
    out = tmp_path/'quality'
    r = q.run(video, out)
    assert r['metrics'][q.METRIC]['value'] == 25
    assert r['protocol']['reference_sha256'] is None
    assert r['protocol']['reference_source'] == 'disabled_by_protocol'
    assert '整帧检查记录' in (out/'report.html').read_text()
    assert q.revalidate(out)[q.METRIC] == r['metrics'][q.METRIC]
    with pytest.raises(TypeError, match='reference'):
        q.run(video, tmp_path/'bad', reference=folder.parent/'avatar.png', protocol_version=v3.VERSION)


def test_text_legibility_cannot_be_double_counted_as_background_damage():
    ob = full_observation()
    ob['checks']['background_artifacts'] = {
        'severity': 'major', 'reason': '文字糊损',
        'evidence': [{'region': 'background', 'severity': 'major', 'frame_ids': ['f0'],
                      'description': '文字糊损', 'defect_kind': 'text_legibility'}]}
    with pytest.raises(ValueError, match='defect_kind/category mismatch'):
        v3.validate_scope(ob, ['f0'])
