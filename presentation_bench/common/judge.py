import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlsplit, urlunsplit
from urllib.request import Request, build_opener, ProxyHandler, urlopen
from presentation_bench.common.data import digest
from presentation_bench.common.media import sha256
from presentation_bench.common.data import write_json
from presentation_bench.common import contracts as oc


CACHE_PROTOCOL = 'judge_request_v2_release_0.3.1'


def normalized_endpoint(endpoint):
    parts = urlsplit(endpoint)
    host = (parts.hostname or '').lower()
    if ':' in host: host = '['+host+']'
    port = parts.port
    if port and (parts.scheme.lower(), port) not in (('https',443),('http',80)):
        host += ':'+str(port)
    return urlunsplit((parts.scheme.lower(), host, parts.path.rstrip('/'), parts.query, ''))


def verify_evidence(sample, evidence, base_dir):
    """Bind observations to the delivered video, extracted audio and pixels."""
    if (evidence['video_sha256'] != sample['provenance']['video_sha256'] or
        sha256(evidence['video']) != evidence['video_sha256']):
        raise ValueError('video identity mismatch')
    audio = evidence.get('audio')
    if not audio or not evidence.get('audio_sha256') or sha256(base_dir/audio) != evidence['audio_sha256']:
        raise ValueError('audio identity missing or changed; extract media again')
    for frame in evidence['frames']:
        if not frame.get('sha256') or sha256(base_dir/frame['path']) != frame['sha256']:
            raise ValueError('frame identity missing or changed: '+frame['id'])
    if evidence.get('asr', {}).get('audio_sha256') not in (None, evidence['audio_sha256']):
        raise ValueError('ASR belongs to a different audio track')
    if any('pcm_sha256' in row for row in evidence.get('transcript', [])):
        import wave
        import hashlib
        with wave.open(str(base_dir/audio), 'rb') as stream:
            rate = stream.getframerate()
            if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
                raise ValueError('utterance evidence must use mono PCM16')
            pcm = stream.readframes(stream.getnframes())
        for row in evidence['transcript']:
            a, b = round(row['start']*rate), round(row['end']*rate)
            if not 0 <= a < b <= len(pcm)//2 or hashlib.sha256(pcm[2*a:2*b]).hexdigest() != row.get('pcm_sha256'):
                raise ValueError('ASR utterance audio changed: '+row['id'])


class Recorder:
    def __init__(self, output, model, endpoint, key, timeout=None):
        self.output, self.model, self.endpoint, self.key = Path(output), model, endpoint, key
        self.timeout = timeout if timeout is not None else float(os.environ.get('BENCH_JUDGE_TIMEOUT', '600'))
        cache = os.environ.get('BENCH_EXPERIMENT_REQUEST_CACHE')
        self.cache = Path(cache) if cache else None
        self.output.mkdir(parents=True, exist_ok=True)

    def request(self, name, prompt, content, *, validate_response=None, repair_guard=None,
                retain_invalid_response=True):
        messages = [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': content}]
        def send(request_messages):
            body = {'model': self.model, 'temperature': 0, 'max_tokens': 8192,
                    'messages': request_messages}
            host = urlparse(self.endpoint).hostname
            if host in ('localhost', '127.0.0.1', '::1'):
                # Repeated JSON fields, evidence IDs and numbers are required.
                body['repetition_penalty'] = 1.0
            # The local service's JSON mode throws HTTP 500 before returning
            # malformed output. Keep its raw reply so our shared retry can check it.
            if host not in ('localhost', '127.0.0.1', '::1'):
                body['response_format'] = {'type': 'json_object'}
            if host == 'ark.cn-beijing.volces.com':
                body['thinking'] = {'type': 'disabled'}
            if host == 'aiplatform.googleapis.com':
                # Match the existing Gemini content evaluator: leave sampling
                # at the model default and budget for reasoning plus JSON.
                body.pop('temperature', None)
                body.update(max_tokens=16384, reasoning_effort='high')
            return self._send(name, body)
        return oc.validated_response(messages, send,
            validate_response or (lambda value: value), repair_guard=repair_guard,
            retain_invalid_response=retain_invalid_response)[2]

    def _send(self, name, body):
        vertex = urlparse(self.endpoint).hostname == 'aiplatform.googleapis.com'
        identity = {'protocol':CACHE_PROTOCOL, 'endpoint':normalized_endpoint(self.endpoint),
                    'model':self.model, 'body_sha256':digest(body),
                    'language':os.environ.get('BENCH_ASR_LANGUAGE','zh')}
        fingerprint = digest(identity)
        target = self.output/(name+'-'+fingerprint[:12]+'.json')
        if not target.exists() and self.cache and (self.cache/target.name).is_file():
            previous = self.cache/target.name
            saved = json.loads(previous.read_text())
            if saved.get('request_sha256') != fingerprint or saved.get('identity') != identity:
                raise ValueError('request cache fingerprint mismatch: '+name)
            write_json(target, {**saved, 'cache_source':{'path':str(previous), 'sha256':sha256(previous)}})
        if target.exists():
            saved = json.loads(target.read_text())
            if saved.get('request_sha256') != fingerprint or saved.get('identity') != identity:
                raise ValueError('cached observation belongs to different input/prompt: '+name)
            raw = saved['response']
        else:
            local = urlparse(self.endpoint).hostname in ('localhost','127.0.0.1','::1')
            opener = build_opener(ProxyHandler({})).open if local else urlopen
            request = Request(self.endpoint.rstrip('/')+'/chat/completions',
                              data=json.dumps(body, ensure_ascii=False).encode(),
                              headers={'Content-Type':'application/json','Authorization':'Bearer '+self.key})
            attempts = int(os.environ.get('BENCH_API_MAX_ATTEMPTS', '1' if local else '3'))
            if not 1 <= attempts <= 10:
                raise ValueError('BENCH_API_MAX_ATTEMPTS must be between 1 and 10')
            for attempt in range(attempts):
                try:
                    if vertex:
                        from presentation_bench.common.vertex import request as vertex_request
                        raw = vertex_request(self.endpoint, self.key, body, self.timeout)
                    else:
                        with opener(request, timeout=self.timeout) as response:
                            raw = json.load(response)
                    break
                except (URLError, TimeoutError, ConnectionError) as exc:
                    retryable = not isinstance(exc, HTTPError) or exc.code in (408, 429, 500, 502, 503, 504)
                    message = str(exc).replace(self.key, '[REDACTED]') if self.key else str(exc)
                    with (self.output/'transport_errors.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps({'request': name, 'attempt': attempt+1,
                            'at': datetime.now(timezone.utc).isoformat(),
                            'error_type': type(exc).__name__, 'error': message,
                            'retryable': retryable}, ensure_ascii=False)+'\n')
                    if not retryable or attempt+1 == attempts:
                        raise
                    print(f'{name}: transport retry {attempt+1}/{attempts-1}', flush=True)
                    time.sleep(3*(attempt+1))
            # No credentials, data URLs or input documents in the raw log.
            write_json(target, {'request_sha256':fingerprint, 'identity':identity, 'model':self.model, 'endpoint':self.endpoint,
                                'prompt':body['messages'][0]['content'], 'response':raw})
        print('Completed '+name, flush=True)
        return raw


def validated_request(client,name,prompt,content,validator):
    value=client.request(name,prompt,content)
    try:return validator(value)
    except (ValueError,KeyError,TypeError) as exc:
        # One schema repair; no retry of valid negative/unknown observations.
        value=client.request(name+'_schema_repair',prompt,content+[{'type':'text','text':json.dumps({
            'invalid_response':value,'schema_error':str(exc)},ensure_ascii=False)}])
        return validator(value)

