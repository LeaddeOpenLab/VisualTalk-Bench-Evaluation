"""The public source release must work without a separate asset download."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

from presentation_bench.benchmark.dataset import load_suite
from scripts import check_release


ROOT = Path(__file__).resolve().parents[1]
DATASET = Path('benchmark/v1/official-100')


def test_git_tracks_official_assets_but_ignores_runtime_files(tmp_path):
    shutil.copyfile(ROOT/'.gitignore', tmp_path/'.gitignore')
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    manifest = json.loads((ROOT/DATASET/'manifest.json').read_text())
    official = [str(DATASET/a['path']) for a in manifest['assets']]
    private = ['.env', 'models/pose.task', 'benchmark/scratch/assets/private.png']
    checked = subprocess.run(['git', '-C', str(tmp_path), 'check-ignore', '--no-index', '--stdin'],
                             input='\n'.join(official+private)+'\n', text=True, capture_output=True)
    assert checked.returncode == 0, checked.stderr
    assert set(checked.stdout.splitlines()) == set(private)


def test_source_archive_contains_complete_hash_verified_official_dataset(tmp_path):
    source = tmp_path/'source'
    for path in check_release.sources():
        target = source/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    command = [sys.executable, str(source/'scripts/check_release.py')]
    subprocess.run([*command, '--write-manifest'], check=True, capture_output=True)
    archive = tmp_path/'release.tar.gz'
    subprocess.run([*command, '--archive', str(archive)], check=True, capture_output=True)
    unpacked = tmp_path/'unpacked'
    with tarfile.open(archive) as stream:
        # This archive was built locally from the public file allowlist above.
        stream.extractall(unpacked)
    root = unpacked/'visualbench-evaluation'
    suite = load_suite(root/DATASET)
    assert suite['manifest']['counts']['requests'] == 100
    assert suite['manifest']['counts']['scenes'] == 140
    assert len(suite['assets']) == 28
    check = [sys.executable, str(root/'scripts/check_release.py')]
    subprocess.run(check, check=True, capture_output=True)
    asset = root/DATASET/next(iter(suite['assets'].values()))['path']
    asset.write_bytes(asset.read_bytes()+b'changed')
    failed = subprocess.run(check, text=True, capture_output=True)
    assert failed.returncode != 0 and 'SHA-256 mismatch:' in failed.stderr
