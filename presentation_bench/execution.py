import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from presentation_bench.common.data import digest, load
from presentation_bench.common.media import sha256


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def execute_step(directory, stage, payload, timeout, python=None, *, cancel_event=None):
    """Immutable attempts, hashed successful outputs, no cache from failed steps."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    state_path = directory/'state.json'
    from presentation_bench.common.assets import model_assets
    assets = model_assets(payload.get('settings',{}), [payload.get('stage')])
    if 'alignment' in assets and payload.get('evidence'):
        from presentation_bench.common.asr import current_evidence
        settings=payload['settings']
        if not current_evidence(load(payload['evidence']),settings.get('asr_model_path'),settings.get('asr_language','zh')):
            raise ValueError('supplied evidence alignment identity changed; use fresh evidence in a new run directory')
    fingerprint = digest({'payload':payload, 'model_assets':assets, 'execution_protocol':'immutable_assets_v2'})
    if state_path.exists():
        state = load(state_path)
        if state['fingerprint'] != fingerprint:
            raise ValueError('stage inputs changed; use a new experiment output')
        if state['status'] == 'complete':
            attempt = directory/state['attempt']
            for name, expected in state['files'].items():
                if sha256(attempt/name) != expected:
                    raise ValueError('cached stage output changed: '+name)
            return load(attempt/'result.json'), True
    attempt = directory/f'attempt-{len(list(directory.glob("attempt-*")))+1:04d}'
    attempt.mkdir()
    save(attempt/'payload.json', payload)
    state = {'fingerprint': fingerprint, 'model_assets':assets, 'attempt': attempt.name, 'status':'running'}
    save(state_path, state)
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise KeyboardInterrupt('batch interrupted')
        with (attempt/'worker.log').open('w') as log:
            process = subprocess.Popen([python or sys.executable, '-m', 'presentation_bench.worker', '--worker', stage,
                                        '--payload', str(attempt/'payload.json'), '--output', str(attempt)],
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                if cancel_event is None:
                    code = process.wait(timeout=timeout)
                else:
                    deadline = time.monotonic()+timeout
                    while True:
                        if cancel_event.is_set(): raise KeyboardInterrupt('batch interrupted')
                        remaining = deadline-time.monotonic()
                        if remaining <= 0: raise subprocess.TimeoutExpired(process.args, timeout)
                        try:
                            code = process.wait(timeout=min(.2, remaining))
                            break
                        except subprocess.TimeoutExpired:
                            continue
            except BaseException:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
        if code:
            raise RuntimeError(f'{stage} exited {code}; see {attempt / "worker.log"}')
        if model_assets(payload.get('settings',{}), [payload.get('stage')]) != assets:
            raise ValueError('model assets changed during execution; use a new experiment output')
        value = load(attempt/'result.json')
        state.update(status='failed' if value.get('retryable_failure') else 'complete', files={str(p.relative_to(attempt)):sha256(p)
                     for p in sorted(attempt.rglob('*')) if p.is_file()})
        if value.get('retryable_failure'):state['error']='retryable request failures in partial result'
        save(state_path, state)
        return value, False
    except BaseException as exc:
        state.update(status='failed', error=str(exc))
        save(state_path, state)
        raise

