import json
import os
import wave
from pathlib import Path
from presentation_bench.common.media import sha256
from presentation_bench.common.data import write_json
from presentation_bench.common.qwen_asr import VERSION, ALIGNMENT_BOUNDS, TIMING as CURRENT_TIMING, MODEL, configuration, recognize, sentence_rows, alignment_identity


def current_evidence(evidence, model_path=None, language=None):
    asr = evidence.get('asr') or {}
    model_path = model_path or os.environ.get('BENCH_ASR_MODEL_PATH')
    try:
        actual = alignment_identity(model_path)
    except OSError:
        return False
    return bool(evidence.get('transcript') and asr.get('protocol') == VERSION
                and asr.get('model') == MODEL and asr.get('alignment_bounds') == ALIGNMENT_BOUNDS
                and asr.get('language') == (language or configuration()['language']) and asr.get('enable_itn') is False
                and asr.get('alignment_identity') == actual
                and asr.get('audio_sha256') == evidence.get('audio_sha256')
                and all(r.get('timing') == CURRENT_TIMING for r in evidence['transcript']))


def transcribe_context(evidence_path, model_path=None, device='cpu'):
    import numpy as np
    path = Path(evidence_path)
    evidence = json.loads(path.read_text())
    audio_path = path.parent / evidence['audio']
    with wave.open(str(audio_path), 'rb') as stream:
        rate = stream.getframerate()
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError('expected mono PCM16')
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').copy()
    if sha256(audio_path) != evidence['audio_sha256']:
        raise ValueError('Audio hash changed before transcription')
    print(f'Qwen-ASR audio-only recognition: {len(samples)/rate:.3f}s; local timestamp alignment on {device}', flush=True)
    response, recognition = recognize(samples, rate, model_path, device)
    rows = sentence_rows(response, samples, rate, media_duration=evidence['media']['duration'])
    evidence['transcript'] = rows
    evidence['asr'] = {**configuration(model_path), 'engine': 'dashscope',
        'device': device, 'audio_sha256': sha256(audio_path), 'protocol': VERSION,
        'segmentation': 'whole-audio recognition; full sentences; commas do not split factual claims',
        'alignment_bounds': ALIGNMENT_BOUNDS,
        'alignment_identity': recognition['alignment_identity'],
        'timing_method': 'Qwen-ASR transcript with local forced-alignment timestamps',
        'raw_response': [response], 'recognition': recognition,
        'sample_rate': rate, 'sample_count': len(samples)}
    write_json(path, evidence)
    for row in rows:
        print(f"{row['id']} {row['start']:.3f}-{row['end']:.3f}: {row['text']}", flush=True)
    return evidence


def transcribe_utterances(evidence_path, model_path=None, device='cpu'):
    return transcribe_context(evidence_path, model_path, device)

