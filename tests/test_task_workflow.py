"""Generation export and automatic submission reuse the unchanged scoring engine."""
import json
from pathlib import Path

import pytest

from presentation_bench.benchmark import dataset, runner, submission, tasks
from presentation_bench.benchmark.cli import main
from presentation_bench.common.data import load
from presentation_bench.common.media import sha256

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def suite():
    return dataset.load_suite(ROOT/'examples/official-mini')


@pytest.fixture
def videos(suite, tmp_path, monkeypatch):
    root = tmp_path/'my agent'
    for c in suite['cases']:
        for s in c['scenes']:
            path = root/tasks.video_path(c['case_id'], s['scene_id'])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'synthetic fixture')
    monkeypatch.setattr(submission, 'probe', lambda p: {'duration': 1})
    monkeypatch.setattr(submission, 'run', lambda *a: '')
    monkeypatch.setattr(runner.batch, 'probe', lambda p: {'duration': 1})
    return root


def test_official_export_resolves_all_inputs_without_answers(tmp_path, capsys):
    output = tmp_path/'tasks'
    assert main(['tasks', 'export', '--output', str(output)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status['requests'] == 100 and status['scenes'] == 140
    rows = dataset.jsonl(output/'tasks.jsonl')
    official = dataset.load_suite(ROOT/'benchmark/v1/official-100')
    assert len(rows) == 100
    for row, original in zip(rows, official['cases']):
        assert row['prompt'] == original['prompt']
        assert row['constraints'] == original['constraints']
        assert set(row) == {'case_id', 'source_id', 'question_id', 'domain', 'language',
                            'prompt', 'scene_count', 'constraints', 'reference_assets', 'avatar_asset', 'scenes'}
        for asset in [*row['reference_assets'], row['avatar_asset']]:
            assert Path(asset['path']).is_absolute()
            assert sha256(asset['path']) == asset['sha256']
        for scene, before in zip(row['scenes'], original['scenes']):
            assert scene == {**before, 'output_video': row['case_id']+'/'+before['scene_id']+'.mp4'}
        assert row['prompt'] in (output/'tasks.md').read_text()
    before = (output/'tasks.jsonl').read_bytes()
    assert main(['tasks', 'export', '--output', str(output)]) == 2
    assert (output/'tasks.jsonl').read_bytes() == before


def test_export_paths_roundtrip_complete_official_roster(tmp_path):
    suite = dataset.load_suite(ROOT/'benchmark/v1/official-100')
    tasks.export_tasks(suite, tmp_path/'tasks')
    root = tmp_path/'videos'
    for task in dataset.jsonl(tmp_path/'tasks/tasks.jsonl'):
        for scene in task['scenes']:
            path = root/scene['output_video']
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    rows = submission.scan_videos(suite, root)
    assert len(rows) == 140 and len({r['case_id'] for r in rows}) == 100
    assert all(r['model_id'] == 'videos' for r in rows)


def test_scan_handles_spaces_uppercase_extensions_and_model_override(suite, videos):
    path = next(videos.rglob('*.mp4'))
    path.rename(path.with_suffix('.MP4'))
    (videos/'notes.txt').write_text('ignored')
    rows = submission.scan_videos(suite, videos, 'custom model')
    assert len(rows) == 5 and all(r['model_id'] == 'custom model' for r in rows)
    assert any(r['video'].endswith('.MP4') for r in rows)
    assert all(Path(r['video']).is_absolute() for r in rows)


@pytest.mark.parametrize('kind', ['duplicate', 'unknown_case', 'unknown_scene'])
def test_scan_rejects_ambiguous_or_unmatched_mp4(suite, videos, kind):
    path = next(videos.rglob('*.mp4'))
    extra = path.with_suffix('.MP4') if kind == 'duplicate' else (
        videos/'unknown/scene-01.mp4' if kind == 'unknown_case' else path.parent/'scene-99.mp4')
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.touch()
    if kind == 'duplicate' and extra.samefile(path):
        pytest.skip('case-insensitive filesystem cannot hold both .mp4 and .MP4 files')
    with pytest.raises(ValueError, match='duplicate|unmatched'):
        submission.scan_videos(suite, videos)


def test_missing_and_empty_video_directories(suite, tmp_path):
    with pytest.raises(ValueError, match='does not exist'):
        submission.scan_videos(suite, tmp_path/'missing')
    with pytest.raises(ValueError, match='no MP4'):
        submission.scan_videos(suite, tmp_path)


def test_directory_run_persists_manifest_and_preserves_resume(suite, videos, tmp_path):
    out = tmp_path/'run'
    cfg = runner.settings()
    first = runner.evaluate(suite, None, out, cfg, videos_dir=videos, mock=True)
    assert first['mode'] == 'mock'
    manifest = out/'submission.jsonl'
    assert submission.validate(suite, manifest)['status'] == 'passed'
    assert load(out/'run_config.json')['identity']['submission_sha256'] == sha256(manifest)
    before = manifest.read_bytes()
    runner.evaluate(suite, None, out, cfg, videos_dir=videos, mock=True, resume=True)
    assert manifest.read_bytes() == before
    with pytest.raises(ValueError, match='new run directory'):
        runner.evaluate(suite, None, out, cfg, videos_dir=videos, model_id='changed', mock=True, resume=True)
    assert manifest.read_bytes() == before
    next(videos.rglob('*.mp4')).write_bytes(b'changed video')
    with pytest.raises(ValueError, match='new run directory'):
        runner.evaluate(suite, None, out, cfg, videos_dir=videos, mock=True, resume=True)
    assert manifest.read_bytes() == before


def test_directory_partial_and_invalid_inputs_use_existing_validation(suite, videos, tmp_path):
    next(videos.rglob('*.mp4')).unlink()
    with pytest.raises(ValueError, match='incomplete'):
        runner.evaluate(suite, None, tmp_path/'full', runner.settings(), videos_dir=videos, mock=True)
    assert load(tmp_path/'full/run_status.json')['status'] == 'validation_failed'
    assert (tmp_path/'full/submission.jsonl').is_file()
    status = runner.evaluate(suite, None, tmp_path/'partial', runner.settings(),
                             videos_dir=videos, mock=True, allow_partial=True)
    assert status['coverage']['my agent']['submitted_scenes'] == 4
    assert len(dataset.jsonl(tmp_path/'partial/scores.jsonl')) == 5


def test_cli_directory_dispatch_and_exclusive_inputs(suite, videos, tmp_path, monkeypatch):
    seen = {}
    def evaluate(suite, path, output, config, **kwargs):
        seen.update(kwargs)
        assert path is None
        return {'status': 'complete'}
    monkeypatch.setattr('presentation_bench.benchmark.cli.evaluate', evaluate)
    args = ['evaluate', '--suite', 'example', '--dataset', str(suite['root']),
            '--videos-dir', str(videos), '--output', str(tmp_path/'run'), '--model-id', 'agent']
    assert main(args) == 0
    assert seen['videos_dir'] == videos and seen['model_id'] == 'agent'
    with pytest.raises(SystemExit):
        main([*args, '--submission', 'manual.jsonl'])


def test_bilingual_readmes_have_the_same_commands():
    import re
    def commands(name):
        return re.findall(r'```(?:bash|dotenv|text)\n(.*?)```', (ROOT/name).read_text(), re.S)
    assert commands('README.md') == commands('README.zh-CN.md')

def test_one_video_trial_accepts_real_mp4_and_binds_official_answer(tmp_path):
    """Exercise the public one-video layout with a genuinely encoded MP4; no Judge API required."""
    import shutil
    import subprocess
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('FFmpeg and ffprobe are required for media integration test')

    suite = dataset.load_suite(ROOT/'benchmark/v1/official-100')
    video_root = tmp_path/'outputs'/'trial-agent'
    video = video_root/'edu_math_001'/'q01'/'scene-01.mp4'
    video.parent.mkdir(parents=True)
    subprocess.run([
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'lavfi', '-i', 'color=c=blue:s=160x90:r=10:d=1.2',
        '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=16000:duration=1.2',
        '-c:v', 'mpeg4', '-c:a', 'aac', '-shortest', str(video),
    ], capture_output=True, text=True, check=True, timeout=30)

    generated = submission.scan_videos(suite, video_root)
    assert generated[0]['case_id'] == 'edu_math_001/q01'
    assert generated[0]['scene_id'] == 'scene-01'
    validation = submission.validate_rows(
        suite, generated, tmp_path/'results'/'trial'/'submission.jsonl',
        allow_partial=True,
    )
    assert validation['status'] == 'passed'
    assert validation['valid_scenes'] == 1
    assert len(validation['missing']) == 139
    active = next(r for r in validation['rows'] if r['generation_status'] == 'complete')
    assert active['media']['audio_present']
    assert active['language'] == 'auto'
    cfg = runner.build_config(suite, validation, tmp_path/'results'/'trial', runner.settings())
    assert cfg['stages'] == suite['protocol']['stages']
    output = next(v for v in cfg['videos'] if v['generation_status'] == 'complete')
    assert Path(output['video']) == video
    bound = load(output['fact_reference'])
    assert bound['standard_answer'] == suite['oracles']['edu_math_001/q01']['standard_answer']


def test_readme_one_video_real_command_reaches_non_mock_evaluator(tmp_path, monkeypatch, capsys):
    """CLI smoke of the documented flags, with the scoring backend isolated."""
    seen = {}
    def capture(suite, submission_path, output, config, **kwargs):
        seen.update(kwargs)
        assert submission_path is None
        return {'status': 'complete', 'mode': 'real'}
    monkeypatch.setattr('presentation_bench.benchmark.cli.evaluate', capture)
    video_root = tmp_path/'outputs'/'trial-agent'
    assert main(['evaluate', '--suite', 'official-100',
                 '--videos-dir', str(video_root),
                 '--output', str(tmp_path/'results'/'trial-agent'),
                 '--allow-partial']) == 0
    assert seen['allow_partial'] is True
    assert seen['videos_dir'] == video_root
    assert not seen.get('mock', False)
    assert json.loads(capsys.readouterr().out)['mode'] == 'real'
