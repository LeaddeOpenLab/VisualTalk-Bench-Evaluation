import json

import pytest
from PIL import Image

from presentation_bench.pointing import scoring as highlight


def judgment(frame='f0'):
    return {'status': 'hit', 'reason': '伸指覆盖橙框内的柱体',
            'observed_gestures': ['index_point'],
            'evidence': [{'frame_id': frame, 'observation': '食指位于橙框内部'}]}


def test_evidence_must_refer_to_supplied_frames_and_uses_source_time():
    frames = [{'id': 'f0', 'time': 24.6}]
    with pytest.raises(ValueError, match='unseen frame'):
        highlight.validate_judgment(judgment('invented'), frames)
    observed = judgment()
    observed['evidence'][0]['time'] = 0
    assert highlight.validate_judgment(observed, frames)['evidence'][0]['time'] == 24.6


def test_highlight_does_not_fill_target_or_mark_hands(tmp_path):
    path = tmp_path/'frame.png'
    original = Image.new('RGB', (100, 80), (10, 20, 30))
    original.putpixel((45, 30), (200, 180, 160))
    original.save(path)
    result = highlight.highlighted_frame(path, {'status': 'located', 'bar_bbox_pixels': [20, 20, 80, 40]})
    assert result.size == original.size
    assert result.getpixel((20, 20)) == (255, 190, 77)
    assert result.getpixel((45, 30)) == (200, 180, 160)
    assert result.getpixel((50, 70)) == original.getpixel((50, 70))


def test_sequence_keeps_all_frames_without_geometry_labels(tmp_path):
    frames = []
    for i in range(3):
        path = tmp_path/f'f{i}.png'
        Image.new('RGB', (100, 80), (10+i, 20, 30)).save(path)
        frames.append({'id': f'f{i}', 'path': path.name, 'time': 24.6+i*.04})
    identity = {'metric': '资产总额', 'series': '2025年末', 'value': '59257.77', 'unit': '亿元'}
    targets = [{'frame_id': f['id'], 'status': 'located', 'bar_bbox_pixels': [20, 20, 80, 40],
                'speech_identity': identity, 'miss_reasons': ['direction_mismatch'],
                'hand_id': 'h0', 'direction_start': [70, 25]} for f in frames]

    class Client:
        model = 'test'
        calls = 0

        def request(self, name, prompt, content):
            self.calls += 1
            if name=='positive_evidence_check':
                assert sum(p['type']=='image_url' for p in content)==2
                assert all('provisional' not in p.get('text','') for p in content)
                return {'frames':[{'frame_id':'f0','gesture':'index_point','relation':'on_target','observation':'指尖接触目标'}]}
            assert sum(p['type'] == 'image_url' for p in content) == 3
            texts = [p['text'] for p in content if p['type'] == 'text']
            assert [json.loads(t)['frame_id'] for t in texts[1:]] == ['f0', 'f1', 'f2']
            assert all(key not in ''.join(texts) for key in ('direction_start', 'hand_id', 'miss_reasons', 'direction_mismatch'))
            return judgment()

    client = Client()
    result = highlight.evaluate(client, {'frames': frames, 'source_fps': 25,
        'window_start': 24.6, 'window_end_exclusive': 24.72}, tmp_path, targets,
        {'status': 'resolved', 'identity': identity}, tmp_path/'out')
    assert client.calls == 2 and result['frame_count'] == 3
    assert result['input_mode'] == 'consecutive_frame_sequence'
    assert not result['native_video_input'] and result['independent_of_geometry']
    assert json.loads((tmp_path/'out/run_status.json').read_text())['status'] == 'complete'


def test_different_target_identity_requires_separate_judgment(tmp_path):
    with pytest.raises(ValueError, match='identity changed'):
        highlight.evaluate(None, {'frames': [{'id': 'f0'}]}, tmp_path,
            [{'frame_id': 'f0', 'speech_identity': {'series': '2024'}}],
            {'status': 'resolved', 'identity': {'series': '2025'}}, tmp_path/'out')


def test_sampling_disclosure_does_not_misread_legacy_manifest():
    old = highlight.sampling_info({'source_fps': 25, 'sampling': 'every consecutive source frame'})
    sampled = highlight.sampling_info({'source_fps': 25, 'sampling': {'hz': 5}})
    assert old['input_mode'] == 'consecutive_frame_sequence' and old['sampling_hz'] is None
    assert sampled['input_mode'] == 'sampled_frame_sequence' and sampled['sampling_hz'] == 5


def test_long_sampled_speech_preserves_frames_and_conflicting_chunk_evidence(tmp_path):
    Image.new('RGB', (100, 80), (10, 20, 30)).save(tmp_path/'frame.png')
    frames = [{'id': f'f{i:03d}', 'time': i*.2, 'path': 'frame.png'} for i in range(65)]
    identity = {'metric': '资产总额', 'series': '2025年末'}
    targets = [{'frame_id': f['id'], 'status': 'located', 'bar_bbox_pixels': [20, 20, 80, 40],
                'speech_identity': identity} for f in frames]

    class Client:
        model = 'test'

        def __init__(self):
            self.cohorts = []

        def request(self, name, prompt, content):
            metadata = json.loads(content[0]['text'])
            ids = metadata['expected_frame_ids']
            self.cohorts.append(ids)
            assert metadata['source_fps'] == 25 and metadata['sampling_hz'] == 5
            assert metadata['input_mode'] == 'sampled_frame_sequence'
            assert len(ids) <= 64 and metadata['frame_count'] == len(ids)
            assert metadata['chunk_count'] == 2
            value = judgment(ids[0])
            value['status'] = 'hit' if len(self.cohorts) == 1 else 'miss'
            return value

    client = Client()
    result = highlight.evaluate(client, {'frames': frames, 'source_fps': 25, 'sampling_hz': 5,
        'window_start': 0, 'window_end_exclusive': 13}, tmp_path, targets,
        {'status': 'resolved', 'identity': identity}, tmp_path/'out')
    assert [fid for cohort in client.cohorts for fid in cohort] == [f['id'] for f in frames]
    assert [len(c) for c in client.cohorts] == [64, 1]
    assert result['status'] == 'unknown'
    assert [c['status'] for c in result['chunks']] == ['hit', 'miss']
    assert [e['frame_id'] for e in result['evidence']] == ['f000', 'f064']
    assert result['frame_count'] == 65 and result['sampling_hz'] == 5


def test_chunk_unknowns_do_not_become_misses_or_hide_conflicts():
    def chunk(status):
        return {'status': status, 'reason': status, 'observed_gestures': ['unknown'], 'evidence': []}
    assert highlight.combine_chunks([chunk('miss'), chunk('unknown')])['status'] == 'unknown'
    assert highlight.combine_chunks([chunk('hit'), chunk('unknown')])['status'] == 'hit'
    assert highlight.combine_chunks([chunk('miss'), chunk('miss')])['status'] == 'miss'
