from pathlib import Path
from presentation_bench.common.media import sha256
import hashlib
import json


BANK_VERSION = 'standard_answer_bank_v1'


VERSION = 'question_standard_answer_v1'


KIND = 'standard_answer'


def make_reference(record, entry, bank_path):
    key = (record['source_id'], record['question_id'])
    if entry is None or not (entry.get('standard_answer') or '').strip():
        raise ValueError('standard answer pending: '+str(key))
    if key != (entry['source_id'], entry['question_id']):
        raise ValueError('standard answer belongs to a different question')
    answer = entry['standard_answer'].strip()
    text = '问题：'+entry['question']+'\n标准答案：'+answer
    return {'version': VERSION, 'kind': KIND, 'source_id': key[0], 'question_id': key[1],
            'video_sha256': record['video_sha256'], 'question': entry['question'],
            'standard_answer': answer, 'answer_bank': str(Path(bank_path).resolve()),
            'answer_bank_sha256': sha256(bank_path),
            'passages': [{'id': 'standard_answer_'+m, 'modality': m, 'text': text}
                         for m in ('speech', 'visual')],
            'policy': 'both modalities use the same supplied question answer; no generation text or PDF fallback'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_reference(path, video_sha256):
    path = Path(path)
    value = json.loads(path.read_text())
    if value.get('version') != VERSION or value.get('video_sha256') != video_sha256:
        raise ValueError('standard answer reference version/video mismatch')
    if value.get('kind') != KIND or any(not isinstance(value.get(k), str) or not value[k].strip()
            for k in ('source_id', 'question_id', 'question', 'standard_answer')):
        raise ValueError('standard answer reference is incomplete')
    text = '问题：'+value['question']+'\n标准答案：'+value['standard_answer'].strip()
    expected = [{'id':'standard_answer_'+m, 'modality':m, 'text':text} for m in ('speech','visual')]
    if value.get('passages') != expected:
        raise ValueError('both modalities must use the supplied standard answer without generated text')
    passages = value.get('passages', [])
    if not passages or {p.get('modality') for p in passages} != {'speech', 'visual'}:
        raise ValueError('prepared reference requires speech and visual passages')
    ids = [p.get('id') for p in passages]
    if len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError('prepared reference passage IDs must be unique')
    if any(not isinstance(p.get('text'), str) or not p['text'].strip() for p in passages):
        raise ValueError('prepared reference text must be nonempty')
    return passages, {'kind': KIND, 'version': value['version'], 'path': str(path.resolve()),
                      'sha256': digest(path), 'video_sha256': video_sha256,
                      'verification_protocol': VERSION,
                      'question':value['question'], 'standard_answer':value['standard_answer'].strip(),
                      **{k:value[k] for k in ('source_id','question_id')}}


def validate_question_answer(reference, question, seen):
    key = (reference['source_id'], reference['question_id'])
    if reference['question'].strip() != question.strip():
        raise ValueError('config question differs from reference question: '+str(key))
    content = (reference['question'].strip(), reference['standard_answer'].strip())
    if key in seen and seen[key] != content:
        raise ValueError('models must share the same question and standard answer: '+str(key))
    seen[key] = content

