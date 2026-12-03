"""Remote transport failures must not discard a whole metric after one attempt."""
import io
import json
from http.client import RemoteDisconnected
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import pytest

from presentation_bench.common import judge as judge


def reply():
    return io.StringIO(json.dumps({'choices': [{'finish_reason': 'stop',
        'message': {'content': '{"readable": false}'}}]}))


@pytest.mark.parametrize('failure', [
    RemoteDisconnected('connection closed'), URLError('TLS EOF'), TimeoutError('timed out'),
    HTTPError('https://example.test', 429, 'rate limit', {}, None),
    HTTPError('https://example.test', 503, 'unavailable', {}, None),
])
def test_remote_transport_retry_preserves_request_and_caches_success(tmp_path, monkeypatch, failure):
    sent, waits = [], []
    def send(request, timeout):
        sent.append(request.data)
        if len(sent) == 1:
            raise failure
        return reply()
    monkeypatch.setattr(judge, 'urlopen', send)
    monkeypatch.setattr(judge.time, 'sleep', waits.append)
    client = judge.Recorder(tmp_path, 'test', 'https://example.test/v1', 'secret-key')
    assert client.request('visual', 'schema', 'original evidence') == {'readable': False}
    assert len(sent) == 2 and sent[0] == sent[1] and waits == [3]
    assert len(list(tmp_path.glob('*.json'))) == 1
    assert client.request('visual', 'schema', 'original evidence') == {'readable': False}
    assert len(sent) == 2
    assert json.loads((tmp_path/'transport_errors.jsonl').read_text())['attempt'] == 1


@pytest.mark.parametrize('status,expected', [(None, 3), (400, 1), (401, 1), (403, 1), (500, 3)])
def test_retry_budget_and_permanent_errors(tmp_path, monkeypatch, status, expected):
    sent = []
    def send(request, timeout):
        sent.append(request.data)
        if status is not None:
            raise HTTPError(request.full_url, status, 'secret-key', {}, None)
        raise RemoteDisconnected('secret-key')
    monkeypatch.setattr(judge, 'urlopen', send)
    monkeypatch.setattr(judge.time, 'sleep', lambda _: None)
    client = judge.Recorder(tmp_path, 'test', 'https://example.test/v1', 'secret-key')
    with pytest.raises((HTTPError, RemoteDisconnected)):
        client.request('visual', 'schema', 'evidence')
    assert len(sent) == expected
    assert not list(tmp_path.glob('*.json'))
    assert 'secret-key' not in (tmp_path/'transport_errors.jsonl').read_text()


def test_local_service_still_bypasses_proxy_without_cloud_retry(tmp_path, monkeypatch):
    calls = []
    def send(request, timeout):
        calls.append(request)
        raise RemoteDisconnected('local service unavailable')
    monkeypatch.setattr(judge, 'build_opener', lambda *args: SimpleNamespace(open=send))
    client = judge.Recorder(tmp_path, 'test', 'http://127.0.0.1:8008/v1', 'local')
    with pytest.raises(RemoteDisconnected):
        client.request('visual', 'schema', 'evidence')
    assert len(calls) == 1


@pytest.mark.parametrize('local', [False, True])
def test_configured_five_attempt_budget_keeps_identical_request(tmp_path, monkeypatch, local):
    monkeypatch.setenv('BENCH_API_MAX_ATTEMPTS','5')
    sent,waits=[],[]
    def send(request,timeout):
        sent.append(request.data)
        if len(sent)<5:raise URLError('temporary disconnect')
        return reply()
    monkeypatch.setattr(judge,'urlopen',send)
    monkeypatch.setattr(judge,'build_opener',lambda *_:SimpleNamespace(open=send))
    monkeypatch.setattr(judge.time,'sleep',waits.append)
    endpoint='http://127.0.0.1:8008/v1' if local else 'https://example.test/v1'
    client=judge.Recorder(tmp_path,'test',endpoint,'secret-key')
    assert client.request('visual','schema','evidence')=={'readable':False}
    assert len(sent)==5 and len(set(sent))==1 and waits==[3,6,9,12]
