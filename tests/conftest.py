"""Exercise the real judge retry flow with deterministic model replies."""
import json

import pytest

from presentation_bench.common.judge import Recorder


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
