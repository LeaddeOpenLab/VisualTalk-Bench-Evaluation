import json

import pytest

from presentation_bench.common.contracts import validated_response


def response(value):
    return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(value)}}]}


def verdict(value):
    assert value['evidence'] == ['actual_frame']
    return value['verdict']


def test_missing_verdict_requires_new_model_response():
    sent=[]
    values=iter([response({'evidence':['actual_frame']}),response({'evidence':['actual_frame'],'verdict':'unknown'})])
    def send(messages):
        sent.append(messages)
        return next(values)
    messages=[{'role':'system','content':'schema'}]
    _,parsed,checked=validated_response(messages,send,verdict)
    assert checked=='unknown' and parsed['verdict']=='unknown'
    assert len(sent)==2 and 'verdict' in sent[1][-1]['content']
    assert messages==[{'role':'system','content':'schema'}]


def test_valid_negative_finding_is_not_retried():
    sent=[]
    def send(messages):
        sent.append(messages)
        return response({'evidence':['actual_frame'],'verdict':'unsupported'})
    assert validated_response([],send,verdict)[2]=='unsupported'
    assert len(sent)==1


def test_truncated_response_has_one_complete_retry_without_copying_the_loop():
    sent = []
    raw = response({'evidence': ['actual_frame'], 'verdict': 'unsupported'})
    truncated = {'choices': [{'finish_reason': 'length', 'message': {'content': 'repeated unfinished JSON'}}]}
    outputs = iter([truncated, raw])
    messages = [{'role': 'user', 'content': 'actual evidence'}]
    def send(value):
        sent.append(value)
        return next(outputs)
    assert validated_response(messages, send, verdict)[2] == 'unsupported'
    assert len(sent) == 2 and sent[1][0] == messages[0]
    assert 'repeated unfinished JSON' not in json.dumps(sent[1])
    with pytest.raises(ValueError, match='incomplete model response: length'):
        validated_response(messages, lambda _: truncated, verdict)


def test_repeated_invalid_response_fails_without_a_score():
    with pytest.raises(ValueError,match='invalid after 2 attempts'):
        validated_response([],lambda _:response({'evidence':['actual_frame']}),verdict)








@pytest.mark.parametrize('fixed', [True, False])
def test_recorder_retries_invalid_json_once_with_original_evidence(tmp_path, monkeypatch, fixed):
    import io
    from types import SimpleNamespace
    from presentation_bench.common.judge import Recorder, CACHE_PROTOCOL
    invalid='{"readable" false}'
    sent=[]
    def send(request, timeout):
        sent.append(json.loads(request.data))
        content='{"readable":false}' if fixed and len(sent)==2 else invalid
        return io.BytesIO(json.dumps({'choices':[{'finish_reason':'stop','message':{'content':content}}]}).encode())
    monkeypatch.setattr('presentation_bench.common.judge.build_opener',lambda *args:SimpleNamespace(open=send))
    client=Recorder(tmp_path,'test','http://127.0.0.1:8008/v1','local')
    if fixed:
        assert client.request('visual','schema',[{'type':'text','text':'actual evidence'}])=={'readable':False}
    else:
        with pytest.raises(ValueError, match='invalid after 2 attempts'):
            client.request('visual','schema',[{'type':'text','text':'actual evidence'}])
    assert len(sent)==2 and len(list(tmp_path.glob('*.json')))==2
    assert sent[1]['messages'][1]['content']==[{'type':'text','text':'actual evidence'}]
    assert all('response_format' not in body for body in sent)


def test_json_and_field_errors_share_the_same_retry_budget(scripted_judge):
    from presentation_bench.pointing.speech import freeze
    transcript = [{'id': 'u1', 'text': '谢谢大家。', 'start': 0., 'end': 1.}]
    client = scripted_judge(['{"segments":', {'segments': []}])
    with pytest.raises(ValueError, match='invalid after 2 attempts'):
        freeze(client, transcript)
    assert len(client.sent) == 2


def test_recorder_reuses_only_identical_request_body(tmp_path,monkeypatch):
    from presentation_bench.common.judge import Recorder, CACHE_PROTOCOL
    from presentation_bench.common.data import digest
    from presentation_bench.common.media import sha256
    cache=tmp_path/'cache';cache.mkdir()
    content=[{'type':'text','text':'actual evidence'}]
    body={'model':'test','temperature':0,'max_tokens':8192,'repetition_penalty':1.0,
          'messages':[{'role':'system','content':'schema'},{'role':'user','content':content}]}
    identity={'protocol':CACHE_PROTOCOL,'endpoint':'http://127.0.0.1:8008/v1','model':'test',
              'body_sha256':digest(body),'language':'zh'}
    monkeypatch.setenv('BENCH_ASR_LANGUAGE','zh')
    fingerprint=digest(identity); name='visual-'+fingerprint[:12]+'.json'
    saved={'request_sha256':fingerprint,'identity':identity,'response':response({'readable':False})}
    (cache/name).write_text(json.dumps(saved))
    monkeypatch.setenv('BENCH_EXPERIMENT_REQUEST_CACHE',str(cache))
    def forbidden(*args,**kwargs): raise AssertionError('cache hit must not call network')
    monkeypatch.setattr('presentation_bench.common.judge.build_opener',forbidden)
    client=Recorder(tmp_path/'new','test','http://127.0.0.1:8008/v1','local')
    assert client.request('visual','schema',content)=={'readable':False}
    copied=json.loads((tmp_path/'new'/name).read_text())
    assert copied['cache_source']['sha256']==sha256(cache/name)
    with pytest.raises(AssertionError,match='network'):
        client.request('visual','schema',[{'type':'text','text':'changed evidence'}])


def test_external_judge_keeps_json_mode_and_disabled_thinking(scripted_judge):
    client = scripted_judge([{'facts': []}])
    client.endpoint = 'https://ark.cn-beijing.volces.com/api/v3'
    assert client.request('visual', 'schema', [{'type': 'text', 'text': 'evidence'}]) == {'facts': []}
    assert client.sent[0]['response_format'] == {'type': 'json_object'}
    assert client.sent[0]['thinking'] == {'type': 'disabled'}
