"""Public YAML configuration is actually consumed and never written back with secrets."""
import json
import os
from pathlib import Path
import subprocess
import sys
import venv

import pytest
import yaml

from presentation_bench.benchmark import dataset, runner, submission
from presentation_bench.benchmark.cli import main


@pytest.mark.skipif(os.name == 'nt', reason='Tests Unix venv interpreter symlinks')
@pytest.mark.parametrize('interpreter_config', ['default', 'relative', 'absolute'])
def test_config_preserves_worker_virtual_environment(tmp_path, monkeypatch, interpreter_config):
    environment = tmp_path/'worker-venv'
    venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
    python = environment/'bin/python'
    assert python.is_symlink()
    monkeypatch.setattr(sys, 'executable', str(python))
    monkeypatch.delenv('VISUALBENCH_POSE_PYTHON', raising=False)
    raw = {}
    if interpreter_config != 'default':
        configured = str(python.relative_to(tmp_path) if interpreter_config == 'relative' else python)
        raw = {'python': configured, 'pose': {'python': configured}}
    path = tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(raw))

    config = runner.settings(path)

    for worker_python in (config['python'], config['pose']['python']):
        prefix = subprocess.check_output(
            [worker_python, '-c', 'import sys; print(sys.prefix)'], text=True).strip()
        assert Path(prefix) == environment


def make_config(path, *, include_separate=False):
    config = {
        'asr': {'api_key': 'unit-asr-secret', 'language': 'auto',
                'model_path': 'weights/aligner', 'device': 'cpu'},
        'judge': {'name': 'unit-vision-model', 'base_url': 'https://judge.example/v1',
                  'api_key': 'unit-judge-secret'},
        'pose': {'model_path': 'weights/pose.task'},
        'runtime': {'workers': 2, 'timeout_seconds': 1900},
    }
    if include_separate:
        config['avatar_judge'] = {'name': 'unit-quality-model',
                                  'base_url': 'https://quality.example/v1',
                                  'api_key': 'unit-quality-secret'}
        config['content_judge'] = {'name': 'unit-content-model',
                                   'base_url': 'https://content.example/v1',
                                   'api_key': 'unit-content-secret'}
    path.write_text(yaml.safe_dump(config))
    return path


def test_config_file_sets_models_paths_and_keys_without_exposing_values(tmp_path, monkeypatch):
    for key in ('DASHSCOPE_API_KEY', 'BENCH_JUDGE_API_KEY',
                'BENCH_AVATAR_JUDGE_API_KEY', 'BENCH_CONTENT_JUDGE_API_KEY'):
        monkeypatch.delenv(key, raising=False)
    path = make_config(tmp_path/'config.yaml')
    config = runner.settings(path)
    assert config['asr_language'] == 'auto'
    assert config['asr_model_path'] == str(tmp_path/'weights/aligner')
    assert config['pose']['model_path'] == str(tmp_path/'weights/pose.task')
    assert config['judge']['name'] == 'unit-vision-model'
    assert config['avatar_judge']['name'] == 'unit-vision-model'
    assert config['content_judge']['name'] == 'unit-vision-model'
    assert config['content_judge']['api_key_env'] == 'BENCH_JUDGE_API_KEY'
    assert config['timeout_seconds'] == 1900
    assert runner.runtime_options(path)['workers'] == 2
    assert os.environ['DASHSCOPE_API_KEY'] == 'unit-asr-secret'
    assert os.environ['BENCH_JUDGE_API_KEY'] == 'unit-judge-secret'
    assert 'secret' not in json.dumps(config)


def test_config_file_allows_separate_judges_and_secrets(tmp_path, monkeypatch):
    path = make_config(tmp_path/'config.yaml', include_separate=True)
    config = runner.settings(path)
    assert config['avatar_judge']['name'] == 'unit-quality-model'
    assert config['avatar_judge']['api_key_env'] == 'BENCH_AVATAR_JUDGE_API_KEY'
    assert config['content_judge']['name'] == 'unit-content-model'
    assert config['content_judge']['api_key_env'] == 'BENCH_CONTENT_JUDGE_API_KEY'
    assert os.environ['BENCH_AVATAR_JUDGE_API_KEY'] == 'unit-quality-secret'
    assert os.environ['BENCH_CONTENT_JUDGE_API_KEY'] == 'unit-content-secret'
    assert 'secret' not in json.dumps(config)


def test_config_file_rejects_misspelled_fields(tmp_path):
    path = make_config(tmp_path/'config.yaml')
    raw = yaml.safe_load(path.read_text())
    raw['asr']['apikey'] = raw['asr'].pop('api_key')
    path.write_text(yaml.safe_dump(raw))
    import pytest
    with pytest.raises(ValueError, match='asr supports'):
        runner.settings(path)


@pytest.mark.parametrize('retries,expected', [(None, 3), (0, 0), (2, 2)])
def test_cli_evaluate_uses_yaml_runtime_workers(tmp_path, monkeypatch, capsys, retries, expected):
    path = make_config(tmp_path/'config.yaml')
    if retries is not None:
        raw = yaml.safe_load(path.read_text())
        raw['runtime']['stage_retries'] = retries
        path.write_text(yaml.safe_dump(raw))
    test_data = Path(__file__).resolve().parents[1]/'examples/official-mini'
    seen = {}
    def capture(suite, submission_path, output, cfg, **kwargs):
        seen.update({'workers': kwargs['workers'], 'model': cfg['judge']['name'],
                     'stage_retries': kwargs['stage_retries']})
        assert 'stage_retries' not in cfg
        return {'status': 'complete'}
    monkeypatch.setattr('presentation_bench.benchmark.cli.evaluate', capture)
    assert main(['evaluate', '--suite', 'example', '--dataset', str(test_data),
                 '--videos-dir', str(tmp_path/'videos'),
                 '--output', str(tmp_path/'result'), '--config', str(path)]) == 0
    assert seen == {'workers': 2, 'model': 'unit-vision-model', 'stage_retries': expected}


@pytest.mark.parametrize('retries', [-1, True, 1.5, '3'])
def test_config_rejects_invalid_stage_retry_count(tmp_path, retries):
    path = make_config(tmp_path/'config.yaml')
    raw = yaml.safe_load(path.read_text())
    raw['runtime']['stage_retries'] = retries
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match='stage_retries'):
        runner.settings(path)


def test_mock_run_does_not_save_credential_values(tmp_path, monkeypatch):
    path = make_config(tmp_path/'config.yaml')
    cfg = runner.settings(path)
    suite = dataset.load_suite(Path(__file__).resolve().parents[1]/'examples/official-mini')
    video_root = tmp_path/'videos'
    for case in suite['cases']:
        for scene in case['scenes']:
            video = video_root/case['case_id']/(scene['scene_id']+'.mp4')
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b'mock video bytes')
    monkeypatch.setattr(submission, 'probe', lambda _: {'duration': 1})
    monkeypatch.setattr(submission, 'run', lambda *args: '')
    monkeypatch.setattr(runner.batch, 'probe', lambda _: {'duration': 1})
    dest = tmp_path/'result'
    runner.evaluate(suite, None, dest, cfg, videos_dir=video_root, mock=True)
    run_config = (dest/'run_config.json').read_text()
    assert 'unit-vision-model' in run_config
    assert 'unit-judge-secret' not in run_config
    assert 'unit-asr-secret' not in run_config
    assert 'unit-judge-secret' not in (dest/'summary.json').read_text()
