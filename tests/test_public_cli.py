"""Core commands must work before optional video/model dependencies are installed."""
import json
import os
from pathlib import Path
import subprocess
import sys

import presentation_bench


def run_without_site_packages(args, cwd):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(presentation_bench.__file__).resolve().parent.parent)
    return subprocess.run([sys.executable, '-S', '-m', 'presentation_bench', *args],
                          cwd=cwd, env=env, capture_output=True, text=True)


def test_cli_help_has_no_optional_import_requirement(tmp_path):
    process = run_without_site_packages(['--help'], tmp_path)
    assert process.returncode == 0, process.stderr
    assert '--config' in process.stdout
    assert 'collect-filings' not in process.stdout


