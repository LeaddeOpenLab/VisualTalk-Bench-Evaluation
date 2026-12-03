"""Vertex native requests for the existing multimodal judge message contract."""

import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
import uuid


def native_body(body):
    contents, system = [], []
    for message in body['messages']:
        content = message['content']
        if isinstance(content, str):
            parts = [{'text': content}]
        else:
            parts = []
            for part in content:
                if part['type'] == 'text':
                    parts.append({'text': part['text']})
                elif part['type'] == 'image_url':
                    match = re.fullmatch(r'data:(image/[\w.+-]+);base64,(.+)', part['image_url']['url'], re.S)
                    if not match:
                        raise ValueError('Vertex judge requires an inline image data URL')
                    parts.append({'inlineData': {'mimeType': match[1], 'data': match[2]}})
                else:
                    raise ValueError('Unsupported judge content type: ' + part['type'])
        if message['role'] == 'system':
            system.extend(parts)
        elif message['role'] in ('user', 'assistant'):
            contents.append({'role': 'model' if message['role'] == 'assistant' else 'user', 'parts': parts})
        else:
            raise ValueError('Unsupported judge role: ' + message['role'])
    generation = {'maxOutputTokens': body.get('max_tokens', 16384)}
    if body.get('response_format', {}).get('type') == 'json_object':
        generation['responseMimeType'] = 'application/json'
    if body.get('reasoning_effort'):
        generation['thinkingConfig'] = {'thinkingLevel': body['reasoning_effort'].upper()}
    if 'temperature' in body:
        generation['temperature'] = body['temperature']
    result = {'contents': contents, 'generationConfig': generation}
    if system:
        result['systemInstruction'] = {'parts': system}
    return result


def normalized_response(raw, model):
    choices = []
    for candidate in raw.get('candidates', []):
        content = ''.join(p['text'] for p in candidate.get('content', {}).get('parts', [])
                          if p.get('text') and not p.get('thought'))
        finish = candidate.get('finishReason')
        choices.append({'index': candidate.get('index', len(choices)),
                        'message': {'role': 'assistant', 'content': content},
                        'finish_reason': {'STOP': 'stop', 'MAX_TOKENS': 'length'}.get(finish, finish)})
    if not choices:
        raise ValueError('Vertex returned no candidate: ' + json.dumps(raw.get('promptFeedback', {})))
    usage = raw.get('usageMetadata', {})
    return {'id': raw.get('responseId') or 'vertex-' + uuid.uuid4().hex,
            'model': raw.get('modelVersion', model), 'choices': choices,
            'usage': {'prompt_tokens': usage.get('promptTokenCount', 0),
                      'completion_tokens': usage.get('candidatesTokenCount', 0),
                      'total_tokens': usage.get('totalTokenCount', 0),
                      'prompt_tokens_details': {'cached_tokens': usage.get('cachedContentTokenCount', 0)},
                      'completion_tokens_details': {'reasoning_tokens': usage.get('thoughtsTokenCount', 0)}},
            'vertex_usage_metadata': usage}


def request(endpoint, key, body, timeout):
    parsed = urlsplit(endpoint)
    if (parsed.scheme != 'https' or parsed.hostname != 'aiplatform.googleapis.com'
            or parsed.path.rstrip('/') not in ('/v1', '/v1beta1') or parsed.query or parsed.fragment
            or parsed.username or parsed.password):
        raise ValueError('Expected official Vertex API-key endpoint /v1 or /v1beta1')
    if not re.fullmatch(r'[\w.-]+', body['model']) or not key or '\n' in key or '\r' in key:
        raise ValueError('Invalid model or API key')
    url = endpoint.rstrip('/') + '/publishers/google/models/' + body['model'] + ':generateContent'
    with tempfile.TemporaryDirectory(prefix='vertex-judge-') as temp:
        payload = Path(temp) / 'payload.json'
        payload.write_text(json.dumps(native_body(body), ensure_ascii=False))
        payload.chmod(0o600)
        args = ['curl', '--silent', '--show-error', '--connect-timeout', '15', '--max-time', str(timeout),
                '--request', 'POST', '--header', '@-', '--header', 'Content-Type: application/json',
                '--data-binary', '@' + str(payload), '--write-out', '\n%{http_code}', url]
        if os.environ.get('VERTEX_HTTP_PROXY'):
            args[1:1] = ['--proxy', os.environ['VERTEX_HTTP_PROXY']]
        try:
            completed = subprocess.run(args, input='x-goog-api-key: ' + key + '\n',
                                       capture_output=True, text=True, timeout=timeout + 5)
        except subprocess.TimeoutExpired:
            raise TimeoutError('Vertex request timed out') from None
    if completed.returncode:
        raise URLError(completed.stderr.replace(key, '[REDACTED]')[:1000])
    text, _, status = completed.stdout.rpartition('\n')
    if not status.isdigit():
        raise URLError('Vertex transport returned no HTTP status')
    if int(status) != 200:
        safe = text.replace(key, '[REDACTED]')[:6000]
        raise HTTPError(url, int(status), safe, {}, io.BytesIO(safe.encode()))
    return normalized_response(json.loads(text), body['model'])
