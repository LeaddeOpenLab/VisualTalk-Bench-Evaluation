import copy
import json

import pytest


def test_gemini_judge_uses_reasoning_budget_and_keeps_json_contract(scripted_judge):
    client = scripted_judge([{'verdict': 'ok'}])
    client.model = 'gemini-3.1-pro-preview'
    client.endpoint = 'https://aiplatform.googleapis.com/v1'
    evidence = [{'type': 'text', 'text': 'observed video evidence'}]
    assert client.request('visual', 'Return a JSON verdict.', evidence) == {'verdict': 'ok'}
    body = client.sent[0]
    assert body['model'] == client.model
    assert body['max_tokens'] == 16384 and body['reasoning_effort'] == 'high'
    assert body['response_format'] == {'type': 'json_object'}
    assert 'temperature' not in body and 'repetition_penalty' not in body
    assert body['messages'][1]['content'] == evidence














def test_json_retry_identifies_keyless_values_without_changing_evidence(scripted_judge):
    malformed = '{"value": "-5.8", "-10.4", "-18.5", "verdict": "unknown"}'
    expected = {'value': '-5.8, -10.4, -18.5', 'verdict': 'unknown'}
    client = scripted_judge([malformed, expected])
    evidence = [{'type': 'text', 'text': 'original evidence'}]
    assert client.request('visual', 'Return string value and verdict.', evidence) == expected
    assert len(client.sent) == 2
    assert client.sent[0]['messages'][1] == client.sent[1]['messages'][1]
    assert client.sent[1]['messages'][-2]['content'] == malformed
    feedback = client.sent[1]['messages'][-1]['content']
    assert 'Invalid JSON near character' in feedback
    assert 'keyless comma-separated values' in feedback
    assert '-10.4' in feedback and '-18.5' in feedback


@pytest.mark.parametrize('finish', ['', None])
def test_missing_completion_marker_gets_one_fresh_retry(finish):
    messages = [{'role': 'user', 'content': 'original evidence'}]
    calls = []
    def send(value):
        calls.append(copy.deepcopy(value))
        return {'choices': [{'finish_reason': finish if len(calls) == 1 else 'stop',
                             'message': {'content': '{"verdict":"unknown"}'}}]}
    _, _, result = oc.validated_response(messages, send, lambda value: value)
    assert result == {'verdict': 'unknown'} and len(calls) == 2
    assert calls[1][0] == messages[0]
    assert all(m['role'] != 'assistant' for m in calls[1])
    with pytest.raises(ValueError, match='incomplete model response'):
        oc.validated_response(messages, lambda _: {'choices': [
            {'finish_reason': finish, 'message': {'content': '{}'}}]}, lambda value: value)

from presentation_bench.common import contracts as oc
from presentation_bench.common import judge as alignment
from presentation_bench.pointing import speech as pointing


def transcript():
    return [{'id': 'utterance_000', 'text': '收入100亿元。', 'start': 0., 'end': 2.,
             'timing': 'silence_bounded_utterance'},
            {'id': 'utterance_001', 'text': '谢谢大家。', 'start': 2., 'end': 3.,
             'timing': 'silence_bounded_utterance'}]


def claim(row, ident, kind):
    return {'id': ident, 'text': row['text'], 'quote': row['text'],
            'segment_ids': [row['id']], 'kind': kind, 'reason': '实际原声'}


def test_reference_normalization_never_guesses_another_number_or_prefix():
    allowed = ['quote_0015', 'quote_0141', 'frame_00015']
    assert oc.reference(' quote_015 ', allowed) == 'quote_0015'
    assert oc.reference('quote_0141', allowed) == 'quote_0141'
    for value in ('quote_16', 'source_15', '15', 15, None):
        assert oc.reference(value, allowed) == value
    assert oc.reference('q001', ['q1', 'q01']) == 'q001'  # ambiguous, not resolvable
    assert oc.reference('q1', ['q1', 'q01']) == 'q1'  # exact supplied ID wins
    assert oc.references('quote_015', allowed) == ['quote_0015']
    assert oc.references(['quote_015', 'quote_015'], allowed) == ['quote_0015'] * 2
    assert oc.references('quote_015,quote_0141', allowed) == ['quote_015,quote_0141']


def test_generated_observation_ids_preserve_all_rows_and_original_response():
    raw = {'claims': [{'id': 's1', 'text': 'A'}, {'id': 's1', 'text': 'B'}, {'text': 'C'}]}
    before = copy.deepcopy(raw)
    result = oc.rows(raw, 'claims', 'claim')
    assert raw == before and len({r['id'] for r in result['claims']}) == 3
    assert [r['text'] for r in result['claims']] == ['A', 'B', 'C']










def test_pointing_retry_reports_missing_ids_and_preserves_valid_target(scripted_judge):
    speech = transcript()
    good = {'kind': 'target', 'utterance_ids': ['utterance_000'],
            'identity': {'metric': '收入', 'series': '', 'value': '100', 'unit': '亿元'},
            'measurement': 'amount', 'reason': '原声数字'}
    fixed = {'kind': 'exclude', 'utterance_ids': 'utterance_1', 'reason': '结束语'}
    client = scripted_judge([{'segments': [good]}, {'segments': [good, fixed]}])
    rows = pointing.freeze(client, speech)
    assert len(client.sent) == 2 and len(rows) == 2
    assert 'missing_ids' in client.sent[1]['messages'][-1]['content']
    assert rows[0]['identity'] == good['identity'] and rows[0]['end'] == 2.
    assert rows[1]['identity'] == dict.fromkeys(('metric', 'series', 'value', 'unit'), '')


def test_pointing_invalid_responses_have_one_shared_retry(scripted_judge):
    client = scripted_judge([{'segments': []}, {'segments': []}])
    with pytest.raises(ValueError, match='invalid after 2 attempts'):
        pointing.freeze(client, transcript())
    assert len(client.sent) == 2




@pytest.mark.parametrize('bad', [{'segments': 'wrong'}, {'segments': [None]}, {}])
def test_broken_pointing_container_still_gets_one_schema_retry(bad, scripted_judge):
    fixed = {'segments': [{'kind': 'unknown', 'utterance_ids': [r['id'] for r in transcript()],
                           'identity': {}, 'reason': '无法确定目标'}]}
    client = scripted_judge([bad, fixed])
    assert len(pointing.freeze(client, transcript())) == 1
    assert len(client.sent) == 2




@pytest.mark.parametrize('spoken, claimed, valid', [('-5.8', '-5.8', True),
    ('-5.8', '5.8', False), ('5.8', '-5.8', False), ('-5.8', '-10.4', False),
    ('+5.8', '5.8', True), ('+5.8', '-5.8', False)])
def test_pointing_numeric_parser_preserves_the_spoken_sign(spoken, claimed, valid):
    speech = [{'id': 'u1', 'start': 0., 'end': 1., 'text': f'同比为{spoken}%。'}]
    plan = {'segments': [{'kind': 'target', 'utterance_ids': ['u1'], 'measurement': 'growth',
                         'identity': {'metric': '收入', 'series': '', 'value': claimed, 'unit': '%'},
                         'reason': '原声数字'}]}
    if valid:
        assert pointing.validate_plan(plan, speech)[0]['identity']['value'] == claimed
    else:
        with pytest.raises(ValueError, match='own speech segment'):
            pointing.validate_plan(plan, speech)


def test_pointing_retry_accepts_a_complete_valid_regrouping(scripted_judge):
    speech = transcript()+[{'id': 'utterance_002', 'text': '结束。', 'start': 3., 'end': 4.}]
    good = {'kind': 'unknown', 'utterance_ids': ['utterance_000', 'utterance_001'],
            'identity': {}, 'reason': '原有未确定目标'}
    replacement = [{'kind': 'exclude', 'utterance_ids': [r['id']], 'reason': '重试改变了分组'} for r in speech]
    client = scripted_judge([{'segments': [good]}, {'segments': replacement}])
    result = pointing.freeze(client, speech)
    assert result == pointing.validate_plan({'segments': replacement}, speech)
    assert [ref for r in result for ref in r['utterance_ids']] == [r['id'] for r in speech]
    assert len(client.sent) == 2


def test_pointing_retry_still_rejects_missing_speech(scripted_judge):
    speech = transcript()
    good = {'kind': 'unknown', 'utterance_ids': ['utterance_000'], 'reason': '原有未确定目标'}
    mixed = {'kind': 'unknown', 'utterance_ids': ['utterance_000'], 'reason': '仍然遗漏第二句'}
    client = scripted_judge([{'segments': [good]}, {'segments': [mixed]}])
    with pytest.raises(ValueError, match='missing_ids'):
        pointing.freeze(client, speech)
    assert len(client.sent) == 2
