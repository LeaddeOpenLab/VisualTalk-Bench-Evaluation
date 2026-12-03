import copy
import json
import shutil
import subprocess

import pytest

from presentation_bench.visual import evaluate as q
from presentation_bench.common.data import digest
from presentation_bench.common.aggregate import aggregate


def observation(**levels):
    checks = {}
    for key in q.CATEGORIES:
        severity = levels.get(key, 'none')
        evidence = [] if severity in ('none', 'unassessable') else [
            {'region': 'hands' if key == 'body_hand_artifacts' else 'face', 'severity': severity,
             'frame_ids': ['f0'], 'description': '可见结构异常'}]
        checks[key] = {'severity': severity, 'reason': '实际画面观察', 'evidence': evidence}
    kinds = {'face_artifacts':'face_structure', 'body_hand_artifacts':'body_structure',
             'background_artifacts':'chart_background_structure', 'blur_or_detail_loss':'blur_or_smoothing',
             'compression_artifacts':'compression', 'rendering_glitches':'compositing'}
    for name, check in checks.items():
        for evidence in check['evidence']: evidence['defect_kind'] = kinds[name]
    return {'checks': checks, 'unassessable_regions': [],
            'scope_checks': {s:{'status':'checked','reason':'fixture','frame_ids':['f0']}
                             for s in ('presenter','charts_text','background')},
            'presenter_duplication': {'status':'absent','reason':'fixture','frame_ids':['f0']}}


def protocol(duration):
    return {'version': q.VERSION, 'duration': duration, 'model': 'test-model', 'prompt_sha256': digest(q.PROMPT),
            'window_seconds': 5., 'sampling_hz': 2., 'video_sha256': 'video'}


def rows(*observations):
    return [{**w, 'observation': ob, 'error': None if ob else 'request failed'} for w, ob in zip(
        q.plan_windows(5*len(observations), [{'id': 'f0', 'time': 0.}], 5), observations)]


@pytest.mark.parametrize('levels,expected', [
    ({}, 100), ({'face_artifacts': 'minor'}, 75),
    ({'face_artifacts': 'minor', 'background_artifacts': 'minor'}, 50),
    ({'face_artifacts': 'major'}, 25),
    ({'face_artifacts': 'major', 'background_artifacts': 'minor'}, 25),
    ({'face_artifacts': 'major', 'body_hand_artifacts': 'major'}, 0),
])
def test_fixed_severity_rubric(levels, expected):
    assert q.clip_score(q.validate_observation(observation(**levels), ['f0'])) == expected


def test_repeated_hand_and_body_evidence_count_as_one_category():
    ob = observation(body_hand_artifacts='major')
    ob['checks']['body_hand_artifacts']['evidence'].append(
        {'region': 'body', 'severity': 'major', 'defect_kind':'body_structure', 'frame_ids': ['f0', 'f1'], 'description': '同类身体异常'})
    assert q.clip_score(q.validate_observation(ob, ['f0', 'f1'])) == 25


def test_misnested_regions_are_recovered_without_changing_judgments():
    expected = observation(face_artifacts='major')
    malformed = {'checks': {**copy.deepcopy(expected['checks']), 'unassessable_regions': []}}
    original = copy.deepcopy(malformed)
    actual, repairs = q.parse_observation(malformed, ['f0'])
    assert actual['checks'] == expected['checks'] and malformed == original
    assert repairs == ['moved_unassessable_regions_to_top_level']
    assert q.clip_score(actual) == 25


def test_misnested_categories_are_recovered_without_changing_judgments():
    expected = observation(compression_artifacts='major', rendering_glitches='minor')
    malformed = copy.deepcopy(expected)
    checks = malformed['checks']
    for key in ('compression_artifacts', 'rendering_glitches'):
        checks['blur_or_detail_loss'][key] = checks.pop(key)
    checks['unassessable_regions'] = malformed.pop('unassessable_regions')
    original = copy.deepcopy(malformed)
    actual, repairs = q.parse_observation(malformed, ['f0'])
    assert actual['checks'] == expected['checks'] and malformed == original
    assert len(repairs) == 3
    assert q.clip_score(actual) == q.clip_score(expected)


@pytest.mark.parametrize('change', ['missing_regions', 'duplicate_category'])
def test_misnested_categories_still_require_complete_unambiguous_evidence(change):
    malformed = observation()
    malformed['compression_artifacts'] = malformed['checks'].pop('compression_artifacts')
    if change == 'missing_regions':
        del malformed['unassessable_regions']
    else:
        malformed['checks']['compression_artifacts'] = copy.deepcopy(malformed['compression_artifacts'])
    with pytest.raises(ValueError):
        q.parse_observation(malformed, ['f0'])


@pytest.mark.parametrize('change', ['missing_category', 'conflicting_regions'])
def test_format_recovery_does_not_invent_or_discard_judgments(change):
    malformed = {'checks': {**observation()['checks'], 'unassessable_regions': []}}
    if change == 'missing_category':
        del malformed['checks']['face_artifacts']
    else:
        malformed['unassessable_regions'] = [{'region': 'hands', 'reason': 'hidden'}]
    with pytest.raises(ValueError):
        q.parse_observation(malformed, ['f0'])


def test_hidden_region_does_not_block_visible_regions():
    ob = observation(body_hand_artifacts='unassessable')
    ob['unassessable_regions'] = [{'region': 'hands', 'reason': '画面外'}, {'region': 'body', 'reason': '画面外'}]
    score = q.score_rows(rows(ob), protocol(5))
    assert score['value'] == 100
    assert score['details']['duration_coverage'] == 1
    assert score['details']['region_coverage']['hands'] == 0
    assert score['details']['category_coverage']['body_hand_artifacts'] == 0


def test_wholly_unassessable_is_not_perfect():
    ob = observation(**{k: 'unassessable' for k in q.CATEGORIES})
    score = q.score_rows(rows(ob), protocol(5))
    assert score['value'] is None and score['status'] == 'skipped'
    assert score['details']['duration_coverage'] == 0


def test_duration_weighting_and_missing_window_coverage():
    planned = q.plan_windows(12, [{'id': 'f0', 'time': t} for t in (0, 5, 10)])
    values = [observation(), None, observation(face_artifacts='major')]
    rs = [{**w, 'observation': ob} for w, ob in zip(planned, values)]
    metric = q.score_rows(rs, protocol(12))
    assert metric['value'] == pytest.approx((5*100+2*25)/7)
    assert metric['details']['duration_coverage'] == pytest.approx(7/12)
    assert metric['details']['score_bounds'] == pytest.approx([550/12, 1050/12])
    assert metric['details']['planned_windows'] == 3


@pytest.mark.parametrize('change', ['bad_frame', 'missing_category', 'no_evidence', 'severity_mismatch', 'hidden_defect'])
def test_invalid_judgments_cannot_become_scores(change):
    ob = observation(face_artifacts='major')
    face = ob['checks']['face_artifacts']
    if change == 'bad_frame':
        face['evidence'][0]['frame_ids'] = ['invented_frame']
    elif change == 'missing_category':
        del ob['checks']['background_artifacts']
    elif change == 'no_evidence':
        face['evidence'] = []
    elif change == 'severity_mismatch':
        face['severity'] = 'minor'
    else:
        ob['unassessable_regions'] = [{'region': 'face', 'reason': '画面外'}]
    with pytest.raises(ValueError):
        q.validate_observation(ob, ['f0'])


def test_empty_tail_window_kept_in_denominator():
    planned = q.plan_windows(5.1, [{'id': 'f0', 'time': 0}])
    assert len(planned) == 2 and planned[1]['frame_ids'] == []
    metric = q.score_rows([{**planned[0], 'observation': observation()}, {**planned[1], 'observation': None}], protocol(5.1))
    assert metric['details']['duration_coverage'] == pytest.approx(5/5.1)




def test_aggregation_rejects_different_sampling():
    first = q.score_rows(rows(observation()), protocol(5))
    second = copy.deepcopy(first)
    second['details']['sampling_hz'] = 1
    with pytest.raises(ValueError, match='protocols/sampling'):
        aggregate([{'metrics': {q.METRIC: first}}, {'metrics': {q.METRIC: second}}])








