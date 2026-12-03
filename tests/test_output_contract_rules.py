"""Contract invariants across lengths, opaque IDs and malformed JSON types."""
import copy
import json
import random

import pytest

from presentation_bench.common import contracts as oc
from presentation_bench.pointing import speech as pointing
from presentation_bench.common import judge as alignment


def sample(count, prefix):
    rng = random.Random(count)
    ids = [f'{prefix}{i:05d}' for i in rng.sample(range(10000), count)]
    return [{'id': ident, 'text': f'第{i+1}项收入为{i+20}万元。', 'start': i*1., 'end': i+.8,
             'timing': 'silence_bounded_utterance'} for i, ident in enumerate(ids)]


def claims(transcript):
    return {'claims': [{'id': f'c{i}', 'text': r['text'], 'quote': r['text'],
                        'segment_ids': [r['id']], 'kind': 'numeric', 'reason': '原声数值'}
                       for i, r in enumerate(transcript)]}


def plan(ids):
    return {'segments': [{'kind': 'unknown', 'utterance_ids': [ident], 'identity': {},
                          'reason': '没有充分证据确定唯一指向目标'} for ident in ids]}




@pytest.mark.parametrize('field', ['utterance_ids', 'identity', 'kind', 'reason'])
@pytest.mark.parametrize('bad', [None, False, 3, {}, [None]])
def test_malformed_field_types_get_one_retry_instead_of_python_exceptions(field, bad, scripted_judge):
    transcript = sample(7, 'segment-'); correct = plan([r['id'] for r in transcript])
    defective = copy.deepcopy(correct); defective['segments'][3][field] = bad
    original = copy.deepcopy(defective)
    client = scripted_judge([defective, correct])
    result = pointing.freeze(client, transcript)
    assert result == pointing.validate_plan(correct, transcript)
    expected_calls = 1 if field == 'identity' and bad == {} else 2
    assert defective == original and len(client.sent) == expected_calls
    if expected_calls == 2:
        assert client.sent[1]['messages'][1] == client.sent[0]['messages'][1]




@pytest.mark.parametrize('field', ['text', 'modality', 'verdict', 'quote_id', 'evidence'])
@pytest.mark.parametrize('bad', [False, 3, {}, [None]])
def test_fact_contract_checks_types_before_citation_lookup(field, bad):
    output = {'facts': [{'id': 'f1', 'text': '收入20万元', 'modality': 'speech', 'verdict': 'unknown',
                         'quote_id': None, 'evidence': ['audio-A']}]}
    output['facts'][0][field] = bad
    with pytest.raises(oc.ContractError) as error:
        oc.validate(output, oc.facts_schema(['page-A'], ['audio-A']))
    path = f'$.facts[0].{field}'
    assert any(i['path'] == path or i['path'].startswith(path+'[') for i in error.value.issues)


def test_json_rules_preserve_valid_data_and_reject_ambiguous_values():
    value = {'quote': '收入-5.8%，单位未变', 'refs': ['a'], 'verdict': None}
    encoded = json.dumps(value, ensure_ascii=False)
    for source in [encoded, '\n'+encoded+'\n', '```json\n'+encoded+'\n```', '```\n'+encoded+'\n```']:
        assert oc.parse_json(source) == value
    for source in ['{"id":"a","id":"b"}', '{"nested":{"id":1,"id":2}}',
                   '{"value":NaN}', '{"value":Infinity}', '{"value":-Infinity}']:
        with pytest.raises(oc.ContractError): oc.parse_json(source)
    with pytest.raises(json.JSONDecodeError): oc.parse_json('Here is the answer: '+encoded)




def test_errors_cover_missing_duplicate_and_unknown_references_together():
    output = {'claims': [{'id': 'f', 'text': '内容', 'quote': '内容', 'kind': 'fact',
                         'segment_ids': ['unknown', 'unknown']}]}
    with pytest.raises(oc.ContractError) as error:
        oc.validate(output, oc.speech_schema(['provided']))
    assert {'required', 'enum', 'uniqueItems'} <= {issue['rule'] for issue in error.value.issues}
