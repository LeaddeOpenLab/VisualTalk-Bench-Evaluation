import pytest
from presentation_bench.pointing.speech import spoken_numbers, validate_plan


@pytest.mark.parametrize('text,expected', [
    ('增速为百分之一百一十六点二八', ['116.28']),
    ('增速为负百分之二十五点一五', ['-25.15']),
    ('增速为百分之负三十三点三八', ['-33.38']),
    ('增速为负25.15%', ['-25.15']),
    ('二零二五年末资产五万九千二百五十七点七七亿元', ['2025', '59257.77']),
    ('收入一百亿元，增加两亿元', ['100', '2']),
    ('和四，', ['4']),
    ('再取算术平方根得到斜边长五。', ['5']),
    ('一切保持一致，统一说明', []),
])
def test_actual_asr_numeric_forms(text, expected):
    assert spoken_numbers(text) == expected


def target(value):
    return {'kind': 'target', 'utterance_ids': ['u0'], 'measurement': 'growth',
            'identity': {'metric': '净利润增速', 'series': '', 'value': value, 'unit': '%'}, 'reason': '原始语音'}


def test_negative_chinese_percentage_keeps_sign_and_original_text():
    speech = [{'id': 'u0', 'text': '净利润增速为负百分之二十五点一五，', 'start': 0, 'end': 3}]
    assert validate_plan({'segments': [target('-25.15')]}, speech)[0]['text'] == speech[0]['text']
    with pytest.raises(ValueError, match='own speech segment'):
        validate_plan({'segments': [target('25.15')]}, speech)


def test_unknown_empty_measurement_does_not_drop_the_segment():
    row = target('')
    row.update(kind='unknown', measurement='', identity=dict.fromkeys(row['identity'], ''))
    speech = [{'id': 'u0', 'text': '图中按增速从高到低排列。', 'start': 0, 'end': 3}]
    result = validate_plan({'segments': [row]}, speech)
    assert result[0]['kind'] == 'unknown' and result[0]['measurement'] == 'other'


def test_chinese_year_remains_context_not_value():
    row = target('2025')
    row['identity'].update(metric='收入', series='2025年', unit='亿元')
    with pytest.raises(ValueError, match='a spoken year is context'):
        validate_plan({'segments': [row]}, [{'id': 'u0', 'text': '二零二五年。', 'start': 0, 'end': 1}])


def test_model_may_quote_chinese_numeral_but_identity_is_normalized():
    row = target('二十五')
    speech = [{'id': 'u0', 'text': '平方相加得到二十五，', 'start': 0, 'end': 2}]
    result = validate_plan({'segments': [row]}, speech)[0]
    assert result['identity']['value'] == '25'
    assert result['raw_identity_value'] == '二十五'
    assert result['text'] == speech[0]['text']
