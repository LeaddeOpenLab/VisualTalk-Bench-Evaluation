import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from presentation_bench.common import vertex as vertex


def test_multimodal_and_repair_messages_preserve_evidence_and_roles():
    body = {'max_tokens': 16384, 'reasoning_effort': 'high', 'response_format': {'type': 'json_object'},
            'messages': [{'role': 'system', 'content': 'Judge the evidence.'},
                         {'role': 'user', 'content': [{'type': 'text', 'text': 'frame 01'},
                          {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,YWJj'}}]},
                         {'role': 'assistant', 'content': '{bad'},
                         {'role': 'user', 'content': 'Repair the JSON.'}]}
    native = vertex.native_body(body)
    assert native['systemInstruction']['parts'] == [{'text': 'Judge the evidence.'}]
    assert [c['role'] for c in native['contents']] == ['user', 'model', 'user']
    assert native['contents'][0]['parts'][1] == {'inlineData': {'mimeType': 'image/png', 'data': 'YWJj'}}
    assert native['generationConfig'] == {'maxOutputTokens': 16384, 'responseMimeType': 'application/json',
                                         'thinkingConfig': {'thinkingLevel': 'HIGH'}}


def test_thoughts_and_truncation_are_not_accepted_as_scored_json():
    raw = {'candidates': [{'content': {'parts': [{'text': 'private reasoning', 'thought': True},
                                               {'text': '{"score":'}]}, 'finishReason': 'MAX_TOKENS'}],
           'usageMetadata': {'promptTokenCount': 10, 'candidatesTokenCount': 3,
                             'thoughtsTokenCount': 20, 'totalTokenCount': 33}}
    result = vertex.normalized_response(raw, 'model')
    assert result['choices'][0]['message']['content'] == '{"score":'
    assert result['choices'][0]['finish_reason'] == 'length'
    assert result['usage']['total_tokens'] == 33
    assert result['usage']['completion_tokens_details']['reasoning_tokens'] == 20


def test_transport_uses_private_body_and_stdin_key_and_preserves_errors(monkeypatch):
    def fake_run(args, **kwargs):
        assert 'secret-key' not in ' '.join(args)
        assert kwargs['input'] == 'x-goog-api-key: secret-key\n'
        payload = Path(args[args.index('--data-binary') + 1][1:])
        assert json.loads(payload.read_text())['contents'][0]['parts'][0]['text'] == 'hello'
        assert payload.stat().st_mode & 0o777 == 0o600
        return SimpleNamespace(returncode=0, stdout='{"error":{"message":"quota exhausted"}}\n429', stderr='')
    monkeypatch.setattr(vertex.subprocess, 'run', fake_run)
    with pytest.raises(vertex.HTTPError, match='quota exhausted') as exc:
        vertex.request('https://aiplatform.googleapis.com/v1', 'secret-key',
                       {'model': 'gemini-3.1-pro-preview', 'messages': [{'role': 'user', 'content': 'hello'}]}, 20)
    assert exc.value.code == 429


def test_disallowed_endpoint_rejected_before_sending_credentials():
    with pytest.raises(ValueError, match='official Vertex'):
        vertex.request('https://example.com/v1', 'secret-key', {}, 20)
