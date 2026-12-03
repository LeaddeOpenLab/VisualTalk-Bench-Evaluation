import copy
import json
import os
from pathlib import Path
import sys

import pytest

from presentation_bench.inputs import prepare
from presentation_bench.common.media import sha256
from presentation_bench.content.references import load_reference
from presentation_bench.batch import read_config


def manifest(tmp_path):
    video = tmp_path/'video.mp4'
    video.write_bytes(b'synthetic identity; preparation hashes without decoding')
    row = {'model_id':'model-a', 'source_id':'task', 'question_id':'q01',
           'question':'2+3?', 'standard_answer':'5', 'video':video.name}
    path = tmp_path/'inputs.json'
    path.write_text(json.dumps({'version':'visualbench_inputs_v1', 'stages':['shared_content'], 'videos':[row]}))
    return path, row


def test_preparation_binds_standard_answer_and_video_from_another_cwd(tmp_path, monkeypatch):
    path, _ = manifest(tmp_path)
    elsewhere = tmp_path/'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    config = prepare(path, tmp_path/'prepared', 'model', 'http://localhost:8008/v1')
    value = read_config(config)
    video = value['videos'][0]
    passages, reference = load_reference(video['fact_reference'], sha256(tmp_path/'video.mp4'))
    assert reference['kind'] == 'standard_answer'
    assert reference['source_id'] == 'task'
    assert {p['modality'] for p in passages} == {'speech', 'visual'}
    assert value['python'] == os.path.abspath(sys.executable)
    assert value['content_judge']['fact_review_protocol'] == 'explanation_fact_correctness_v1'
    (tmp_path/'video.mp4').write_bytes(b'changed')
    with pytest.raises(ValueError):
        load_reference(video['fact_reference'], sha256(tmp_path/'video.mp4'))


@pytest.mark.parametrize('change', ['answer', 'duplicate', 'missing_video'])
def test_invalid_cohort_fails_before_writing_output(tmp_path, change):
    path, row = manifest(tmp_path)
    value = json.loads(path.read_text())
    extra = copy.deepcopy(row)
    if change == 'answer':
        extra.update(model_id='model-b', standard_answer='different answer')
        value['videos'].append(extra)
    elif change == 'duplicate':
        value['videos'].append(extra)
    else:
        value['videos'][0]['video'] = 'missing.mp4'
    path.write_text(json.dumps(value))
    out = tmp_path/'prepared'
    with pytest.raises((ValueError, OSError)):
        prepare(path, out, 'model', 'http://localhost:8008/v1')
    assert not out.exists()


def test_gemini_preparation_needs_no_implicit_credential_file(tmp_path):
    path, _ = manifest(tmp_path)
    config = prepare(path, tmp_path/'prepared', 'model', 'https://aiplatform.googleapis.com/v1', 'gemini')
    value = read_config(config)
    assert value['content_judge']['provider'] == 'gemini'
    assert 'key_file' not in value['content_judge']

