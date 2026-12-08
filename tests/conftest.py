"""Exercise the real judge retry flow with deterministic model replies."""
import json

import pytest

from presentation_bench.common.judge import Recorder


@pytest.fixture(autouse=True)
def synthetic_model_assets(tmp_path, monkeypatch):
    """Offline fixtures only: production must fingerprint real local model files."""
    from presentation_bench import batch
    from presentation_bench.common import qwen_asr
    models=tmp_path/'synthetic-models'
    aligner=models/'aligner';aligner.mkdir(parents=True)
    for name in ('model.pt','config.yaml','tokens.json','seg_dict','am.mvn'):
        (aligner/name).write_bytes(b'synthetic alignment asset A')
    (models/'pose_landmarker_lite.task').write_bytes(b'synthetic pose asset A')
    monkeypatch.setattr(qwen_asr,'DEFAULT_ALIGNER',aligner)
    monkeypatch.setattr(batch,'DEFAULT_ALIGNER',aligner)
    monkeypatch.setattr(batch,'MODELS',models)
    monkeypatch.setenv('BENCH_ASR_MODEL_PATH',str(aligner))
    return models


@pytest.fixture
def scripted_judge():
    class ScriptedJudge(Recorder):
        def __init__(self, replies):
            self.replies = iter(replies)
            self.sent = []
            self.model = 'test'
            self.endpoint = 'http://127.0.0.1:8008/v1'

        def _send(self, name, body):
            self.sent.append(body)
            value = next(self.replies)
            content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            return {'choices': [{'finish_reason': 'stop', 'message': {'content': content}}]}
    return ScriptedJudge
