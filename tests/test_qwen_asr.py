import hashlib
import io
import json
import wave
from types import SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pytest

from presentation_bench.common import qwen_asr as asr
from presentation_bench.common.asr import current_evidence


@pytest.mark.parametrize('language', ['zh', 'en'])
def test_cloud_request_is_audio_only_and_disables_itn(monkeypatch, language):
    monkeypatch.setenv('BENCH_ASR_LANGUAGE', language)
    seen = []
    monkeypatch.setattr(asr, 'api_key', lambda: 'test-key')
    monkeypatch.setenv('HTTPS_PROXY', 'http://127.0.0.1:17898')
    def send(request, timeout):
        seen.append(json.loads(request.data))
        assert request.get_header('Authorization') == 'Bearer test-key'
        return io.StringIO(json.dumps({'choices': [{'message': {'content': '勾股定理。'}}]}))
    def direct_opener(handler):
        assert isinstance(handler, asr.ProxyHandler) and handler.proxies == {}
        return SimpleNamespace(open=send)
    monkeypatch.setattr(asr, 'build_opener', direct_opener)
    assert asr.request_transcript(b'wav')['text'] == '勾股定理。'
    body = seen[0]
    assert body['model'] == 'qwen3-asr-flash'
    assert body['asr_options'] == {'language': language, 'enable_itn': False}
    assert len(body['messages']) == 1
    assert body['messages'][0]['content'] == [
        {'type': 'input_audio', 'input_audio': {'data': 'data:audio/wav;base64,d2F2'}}]
    assert asr.os.environ['HTTPS_PROXY'] == 'http://127.0.0.1:17898'


def test_cloud_cache_reuses_audio_but_separates_changed_pcm(monkeypatch, tmp_path):
    monkeypatch.setattr(asr, 'CACHE', tmp_path)
    calls = []
    def recognize(wav):
        with wave.open(io.BytesIO(wav)) as stream:
            assert (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) == (1, 16000, 2)
        calls.append(wav)
        return {'text': '三角形。', 'response': {'usage': {'seconds': 1}}}
    monkeypatch.setattr(asr, 'request_transcript', recognize)
    pcm = np.zeros(16000, dtype='<i2')
    first = asr.transcribe_pcm(pcm)
    assert asr.transcribe_pcm(pcm) == first
    assert len(calls) == 1
    pcm[0] = 1
    assert asr.transcribe_pcm(pcm)['cache_path'] != first['cache_path']
    assert len(calls) == 2


def test_language_separates_audio_cache_and_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr(asr, 'CACHE', tmp_path)
    calls = []
    def recognize(wav):
        calls.append(asr.language())
        return {'text': 'Hello.', 'response': {}}
    monkeypatch.setattr(asr, 'request_transcript', recognize)
    pcm = np.zeros(16000, dtype='<i2')
    monkeypatch.setenv('BENCH_ASR_LANGUAGE', 'zh')
    first = asr.transcribe_pcm(pcm)
    evidence = {'audio_sha256': 'abc', 'transcript': [{'timing': asr.TIMING}],
                'asr': {**asr.configuration(), 'alignment_identity':asr.alignment_identity(), 'audio_sha256': 'abc', 'protocol': asr.VERSION,
                        'alignment_bounds': asr.ALIGNMENT_BOUNDS}}
    assert current_evidence(evidence)
    monkeypatch.setenv('BENCH_ASR_LANGUAGE', 'en')
    second = asr.transcribe_pcm(pcm)
    assert second['cache_path'] != first['cache_path']
    assert asr.transcribe_pcm(pcm) == second
    assert calls == ['zh', 'en']
    assert not current_evidence(evidence)
    evidence['asr']['language'] = 'en'
    assert current_evidence(evidence)


def test_auth_failure_is_not_cached_or_replaced_by_local_asr(monkeypatch, tmp_path):
    monkeypatch.setattr(asr, 'CACHE', tmp_path)
    monkeypatch.setattr(asr, 'api_key', lambda: 'secret-value')
    def denied(*args, **kwargs):
        raise HTTPError(asr.ENDPOINT, 401, 'secret-value', {}, None)
    monkeypatch.setattr(asr, 'build_opener', lambda *_: SimpleNamespace(open=denied))
    with pytest.raises(RuntimeError, match='HTTP 401; no local ASR fallback') as error:
        asr.transcribe_pcm(np.zeros(100, dtype='<i2'))
    assert 'secret-value' not in str(error.value)
    assert not list(tmp_path.glob('*.json'))


def test_asr_five_attempt_budget_preserves_audio_request(monkeypatch):
    monkeypatch.setenv('BENCH_API_MAX_ATTEMPTS','5')
    monkeypatch.setattr(asr,'api_key',lambda:'test-key')
    sent,waits=[],[]
    def send(request,timeout):
        sent.append(request.data)
        if len(sent)<5:raise ConnectionResetError('temporary reset')
        return io.StringIO(json.dumps({'choices':[{'message':{'content':'Recognized speech.'}}]}))
    monkeypatch.setattr(asr,'build_opener',lambda *_:SimpleNamespace(open=send))
    monkeypatch.setattr(asr.time,'sleep',waits.append)
    assert asr.request_transcript(b'wav')['text']=='Recognized speech.'
    assert len(sent)==5 and len(set(sent))==1 and waits==[2,4,6,8]


def aligned(text):
    tokens = asr.lexical_tokens(text)
    return {'text': ' '.join(tokens), 'timestamp': [[i*100, (i+1)*100] for i in range(len(tokens))]}


def test_full_sentence_keeps_dependent_clauses_and_pcm_proof():
    text = '把百分数变成小数，只需去掉百分号，并将小数点向左移动两位。下一句。'
    raw = asr.attach_timestamps(text, aligned(text), 10)
    samples = np.zeros(16000*10, dtype='<i2')
    rows = asr.sentence_rows(raw, samples, 16000, 10)
    assert [r['text'] for r in rows] == [text[:-4], '下一句。']
    assert ''.join(r['text'] for r in rows) == text
    for row in rows:
        a, b = round(row['start']*16000), round(row['end']*16000)
        assert row['pcm_sha256'] == hashlib.sha256(samples[a:b].tobytes()).hexdigest()


def test_alignment_preserves_numbers_and_rejects_missing_tokens_or_bad_times():
    text = '2024年下降-16.28%，收入264.46亿元。'
    assert ''.join(asr.attach_timestamps(text, aligned(text), 10)['words']) == text
    with pytest.raises(ValueError, match='changed or dropped'):
        asr.attach_timestamps('勾股定理。', aligned('股定理。'), 10)
    raw = aligned('勾股定理。')
    raw['timestamp'][1] = [0, 200]
    with pytest.raises(ValueError, match='Nonmonotonic'):
        asr.attach_timestamps('勾股定理。', raw, 10)
    with pytest.raises(ValueError, match='out-of-bounds'):
        asr.attach_timestamps('勾股定理。', aligned('勾股定理。'), .2)


def test_new_evidence_gate_rejects_legacy_asr_and_different_audio():
    evidence = {'audio_sha256': 'abc', 'transcript': [{'timing': asr.TIMING}],
                'asr': {**asr.configuration(), 'alignment_identity':asr.alignment_identity(), 'audio_sha256': 'abc', 'protocol': asr.VERSION,
                        'alignment_bounds': asr.ALIGNMENT_BOUNDS}}
    assert current_evidence(evidence)
    evidence['asr']['model'] = 'SenseVoiceSmall'
    assert not current_evidence(evidence)
    evidence['asr']['model'] = asr.MODEL
    evidence['audio_sha256'] = 'changed'
    assert not current_evidence(evidence)
    assert asr.aligner_path() == asr.DEFAULT_ALIGNER


def test_alignment_cache_avoids_model_reload_and_invalidates_changed_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(asr, 'CACHE', tmp_path/'cache')
    model = tmp_path/'aligner'
    model.mkdir()
    for name in ('model.pt', 'config.yaml', 'tokens.json', 'seg_dict', 'am.mvn'):
        (model/name).write_text('fixture')
    calls = []
    class Aligner:
        def generate(self, **kwargs):
            calls.append(kwargs)
            return [aligned('收入。')]
    monkeypatch.setattr(asr, 'load_aligner', lambda *args: Aligner())
    monkeypatch.setattr(asr, 'request_transcript', lambda _: {'text': '收入。', 'response': {}})
    pcm = np.zeros(16000, dtype='<i2')
    first = asr.recognize(pcm, model_path=model)
    assert asr.recognize(pcm, model_path=model) == first
    assert len(calls) == 1
    (model/'model.pt').write_text('updated fixture')
    assert asr.recognize(pcm, model_path=model)[1]['alignment_cache_path'] != first[1]['alignment_cache_path']
    assert len(calls) == 2
