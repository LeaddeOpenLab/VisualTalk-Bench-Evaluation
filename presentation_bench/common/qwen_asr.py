"""Cloud Qwen-ASR transcription and local audio/text alignment, without a reference script."""

import base64
import fcntl
from functools import lru_cache
import hashlib
from http.client import RemoteDisconnected
import io
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler
import wave
from presentation_bench.common.media import sha256
from presentation_bench.common.data import write_json
from presentation_bench.runtime import MODELS, CACHE as RUNTIME_CACHE


MODEL = 'qwen3-asr-flash'
ENDPOINT = 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions'
DEFAULT_ALIGNER = MODELS/'speech_timestamp_prediction-v1-16k-offline'
CACHE = RUNTIME_CACHE/'qwen_asr_flash'
VERSION = 'qwen3_asr_flash_fa_zh_v1'
TIMING = 'qwen_asr_forced_aligned_sentence'
ALIGNMENT_BOUNDS = 'fa_zh_audio_video_bounds_v1'


def aligner_path(path=None):
    if path is None:
        return DEFAULT_ALIGNER
    return Path(path).resolve()


def language():
    value = os.environ.get('BENCH_ASR_LANGUAGE', 'zh')
    if value not in ('zh', 'en'):
        raise ValueError('BENCH_ASR_LANGUAGE must be zh or en')
    return value


def configuration(path=None):
    return {'provider': 'dashscope', 'model': MODEL, 'endpoint': ENDPOINT,
            'language': language(), 'enable_itn': False,
            'alignment_model_path': str(aligner_path(path))}


def api_key():
    key = os.environ.get('DASHSCOPE_API_KEY')
    if not key:
        raise ValueError('DASHSCOPE_API_KEY is required for Qwen-ASR; no local ASR fallback')
    return key


def request_transcript(wav):
    key = api_key()
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': [
        {'type': 'input_audio', 'input_audio': {'data':
            'data:audio/wav;base64,' + base64.b64encode(wav).decode()}}]}],
        'asr_options': {'language': language(), 'enable_itn': False}, 'stream': False}
    request = Request(ENDPOINT, data=json.dumps(body).encode(),
                      headers={'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'})
    # DashScope is directly reachable; do not inherit the Gemini proxy route.
    opener = build_opener(ProxyHandler({}))
    attempts = int(os.environ.get('BENCH_API_MAX_ATTEMPTS', '3'))
    if not 1 <= attempts <= 10:
        raise ValueError('BENCH_API_MAX_ATTEMPTS must be between 1 and 10')
    for attempt in range(attempts):
        try:
            with opener.open(request, timeout=120) as response:
                raw = json.load(response)
            text = raw['choices'][0]['message']['content']
            if not isinstance(text, str) or not text.strip():
                raise ValueError('Qwen-ASR returned an empty transcript')
            return {'text': text.strip(), 'response': raw}
        except HTTPError as exc:
            if exc.code in (408, 429, 500, 502, 503, 504) and attempt+1 < attempts:
                print(f'Qwen-ASR HTTP {exc.code}: retry {attempt+1}/{attempts-1}',flush=True)
                time.sleep(2*(attempt+1))
                continue
            raise RuntimeError(f'Qwen-ASR HTTP {exc.code}; no local ASR fallback') from None
        except (URLError, TimeoutError, ConnectionError, RemoteDisconnected) as exc:
            if attempt+1 < attempts:
                print(f'Qwen-ASR {type(exc).__name__}: retry {attempt+1}/{attempts-1}',flush=True)
                time.sleep(2*(attempt+1))
                continue
            raise RuntimeError('Qwen-ASR transport failure: '+str(exc).replace(key, '[REDACTED]')) from None


def transcribe_pcm(samples, rate=16000):
    import numpy as np
    pcm = np.asarray(samples, dtype='<i2').tobytes()
    if rate != 16000 or not pcm:
        raise ValueError('Qwen-ASR requires nonempty mono PCM16 at 16 kHz')
    identity = {'model': MODEL, 'endpoint': ENDPOINT, 'language': language(), 'enable_itn': False,
                'sample_rate': rate, 'pcm_sha256': hashlib.sha256(pcm).hexdigest()}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE/(fingerprint+'.json')
    with (CACHE/(fingerprint+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            value = json.loads(target.read_text())
            if value['identity'] != identity or hashlib.sha256(value['text'].encode()).hexdigest() != value['text_sha256']:
                raise ValueError('Qwen-ASR cache identity/text changed')
        else:
            stream = io.BytesIO()
            with wave.open(stream, 'wb') as audio:
                audio.setnchannels(1); audio.setsampwidth(2); audio.setframerate(rate)
                audio.writeframes(pcm)
            tick = time.monotonic()
            value = request_transcript(stream.getvalue())
            value.update(identity=identity, request_seconds=time.monotonic()-tick,
                         text_sha256=hashlib.sha256(value['text'].encode()).hexdigest())
            write_json(target, value)
    return {**value, 'cache_path': str(target), 'cache_sha256': sha256(target)}


@lru_cache(maxsize=2)
def load_aligner(path, device):
    from funasr import AutoModel
    import torch
    if not (Path(path)/'model.pt').is_file():
        raise ValueError('Timestamp alignment model missing: '+str(path))
    torch.set_num_threads(4)
    return AutoModel(model=str(path), device=device, disable_update=True, disable_pbar=True)


def lexical_tokens(text):
    # The timestamp model accepts Chinese characters and English words.
    # Punctuation stays in the cloud transcript; it is not a spoken token.
    return re.findall(r'[A-Za-z]+(?:\'[A-Za-z]+)*|\d+|[^\W\d_]', text, re.UNICODE)


def attach_timestamps(text, aligned, duration):
    original = lexical_tokens(text)
    actual = lexical_tokens(aligned['text'])
    if ''.join(original).lower() != ''.join(actual).lower():
        raise ValueError('Timestamp aligner changed or dropped recognized text')
    spans = aligned.get('timestamp', [])
    if len(actual) != len(spans) or not spans:
        raise ValueError('Timestamp aligner token/time count mismatch')
    # Map the aligned tokens onto the exact original text. Never allocate time
    # by character count or replace cloud recognition with the reference script.
    matches = list(re.finditer(r'[A-Za-z]+(?:\'[A-Za-z]+)*|\d+|[^\W\d_]', text, re.UNICODE))
    if [x.lower() for x in original] != [x.lower() for x in actual]:
        raise ValueError('Timestamp aligner changed token boundaries')
    words, times, previous = [], [], 0.0
    for i, (match, pair) in enumerate(zip(matches, spans)):
        if len(pair) != 2 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in pair):
            raise ValueError('Invalid forced-alignment timestamp')
        a, b = [float(v) for v in pair]
        if a < previous-1e-6 or min(b, duration*1000) <= a or b > duration*1000+60:
            raise ValueError('Nonmonotonic or out-of-bounds forced alignment')
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        start = 0 if i == 0 else match.start()
        words.append(text[start:end])
        times.append([a, min(b, duration*1000)])
        previous = b
    if ''.join(words) != text:
        raise ValueError('Aligned transcript lost original characters')
    return {'text': text, 'words': words, 'timestamp': times}


def recognize(samples, rate=16000, model_path=None, device='cpu'):
    import numpy as np
    cloud = transcribe_pcm(samples, rate)
    path = aligner_path(model_path)
    tokens = lexical_tokens(cloud['text'])
    if not tokens:
        raise ValueError('Qwen-ASR transcript contains no spoken tokens')
    identity = {'protocol': VERSION, 'pcm_sha256': cloud['identity']['pcm_sha256'],
                'text_sha256': cloud['text_sha256'], 'sample_rate': rate, 'device': device,
                'files': {name: sha256(path/name) for name in
                          ('model.pt', 'config.yaml', 'tokens.json', 'seg_dict', 'am.mvn')}}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = CACHE/'alignment'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/(fingerprint+'.json')
    with (folder/(fingerprint+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            value = json.loads(target.read_text())
            if value['identity'] != identity:
                raise ValueError('Alignment cache identity changed')
            aligned = value['response']
        else:
            aligner = load_aligner(str(path), device)
            aligned = aligner.generate(input=(np.asarray(samples, dtype=np.float32)/32768,
                                             ' '.join(tokens)), data_type=('sound', 'text'))[0]
            attach_timestamps(cloud['text'], aligned, len(samples)/rate)
            write_json(target, {'identity': identity, 'response': aligned})
    timed = attach_timestamps(cloud['text'], aligned, len(samples)/rate)
    return timed, {**cloud, 'alignment_response': aligned,
                   'alignment_model_path': str(path), 'alignment_model_sha256': identity['files']['model.pt'],
                   'alignment_cache_path': str(target), 'alignment_cache_sha256': sha256(target)}


def sentence_rows(response, samples, rate, media_duration=None):
    import math
    text, words, times = response['text'], response['words'], response['timestamp']
    if not words or len(words) != len(times) or ''.join(words) != text:
        raise ValueError('Recognized text and forced alignment do not match')
    limit = min(len(samples), math.floor(media_duration*rate)) if media_duration is not None else len(samples)
    rows, first = [], 0
    for i, word in enumerate(words):
        # Keep dependent clauses together; comma/semicolon are not sentence ends.
        terminal = bool(re.search(r'[。！？!?][\s”’\"\']*$', word))
        if not terminal and i+1 < len(words):
            continue
        a = round(times[first][0]*rate/1000)
        raw_end = times[i][1]*rate/1000
        b = min(round(raw_end), limit)
        if not 0 <= a < b or raw_end > limit+.06*rate:
            raise ValueError('Sentence forced alignment exceeds actual video/audio bounds')
        rows.append({'id':f'utterance_{len(rows):03d}', 'start':a/rate, 'end':b/rate,
                     'text':''.join(words[first:i+1]), 'timing':TIMING,
                     'token_range':[first,i+1], 'pcm_sha256':hashlib.sha256(samples[a:b].tobytes()).hexdigest()})
        first = i+1
    return rows


