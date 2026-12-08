import copy
import hashlib
import math
from pathlib import Path
from urllib.parse import urlparse
from presentation_bench.common.data import load
from presentation_bench.common.judge import verify_evidence
from presentation_bench.common.asr import current_evidence
from presentation_bench.execution import save
from presentation_bench.common.media import sha256
from presentation_bench.common.data import result
from presentation_bench.content import facts as fact_correctness


STANDARD_ANSWER_VERSION = 'scene_standard_answer_2fps_v2_speech_without_frames'


def sample_2fps(evidence, base):
    selected = copy.deepcopy(evidence)
    available = selected['frames']
    frames, position = [], 0
    for tick in range(math.ceil(selected['media']['duration'] * 2)):
        while position < len(available) and available[position]['time'] < tick / 2 - 1e-6:
            position += 1
        if position < len(available) and (not frames or frames[-1]['id'] != available[position]['id']):
            frames.append(available[position])
    if not frames:
        raise ValueError('no sampled video frames')
    if frames[-1]['id'] != available[-1]['id']:
        frames.append(available[-1])
    for frame in frames:
        frame['path'] = str((base / frame['path']).resolve())
    selected['audio'] = str((base / selected['audio']).resolve())
    selected['frames'] = frames
    selected['sampling'] = {
        'fps': 2, 'total_frame_limit': None, 'count': len(frames),
        'timestamp_method': 'first shared decoded frame at/after each 0.5s grid point, plus actual tail',
        'source_frame_count': len(available), 'source_sampling': evidence['sampling'],
        'first_pts': frames[0]['time'], 'last_pts': frames[-1]['time'],
        'max_gap_seconds': max((b['time']-a['time'] for a,b in zip(frames,frames[1:])), default=0),
        'tail_frame_duration': (evidence.get('decoded_tail') or {}).get('frame_duration')}
    return selected


def run(sample, evidence_path, settings, output):
    # Batch workers isolate the per-video observer configuration.
    from presentation_bench.content import observation as shared
    out = Path(output)
    source = Path(evidence_path)
    evidence = load(source)
    verify_evidence(sample, evidence, source.parent)
    if not current_evidence(evidence):
        raise ValueError('Qwen-ASR evidence required; run media preparation first')
    evidence = sample_2fps(evidence, source.parent)
    shared.OUT = out
    reference = sample['input']['fact_reference']
    reference_kind = reference['kind']
    if reference_kind != 'standard_answer':
        raise ValueError('standard answer reference required')
    protocol = STANDARD_ANSWER_VERSION
    shared.VERSION = protocol
    shared.MODEL = settings['name']
    shared.ENDPOINT = settings['base_url']
    shared.PROVIDER = settings['provider']
    shared.FACT_REVIEW_PROTOCOL = settings.get('fact_review_protocol', fact_correctness.VERSION)
    shared.FACT_REVIEW_WORKERS = settings.get('fact_review_workers', 4)
    shared.OBSERVATION_WORKERS = settings.get('observation_workers', 1)
    shared.MAX_TOKENS = 16384 if shared.PROVIDER == 'gemini' else 4096
    if shared.PROVIDER == 'gemini':
        parsed = urlparse(shared.ENDPOINT)
        if parsed.scheme != 'https' or parsed.hostname != 'aiplatform.googleapis.com':
            raise ValueError('Gemini credentials require the official HTTPS endpoint')
        shared.KEY_FILE = Path(settings['key_file']) if settings.get('key_file') else None
    # Same judgments and weights, with domain-neutral wording for education.
    shared.OBSERVE = shared.OBSERVE.replace('业务事实', '事实').replace('业务断言', '事实断言').replace('业务内容', '内容').replace('业务信息', '实质信息')
    policy = {**shared.POLICY, 'protocol': protocol, 'model': shared.MODEL,
              'endpoint': shared.ENDPOINT, 'provider': shared.PROVIDER,
              'frame_selection': evidence['sampling']['timestamp_method'],
              'observation_prompt_sha256': hashlib.sha256(shared.OBSERVE.encode()).hexdigest(),
              'fact_prompt_sha256': hashlib.sha256(shared.fact_review_prompt(reference_kind, shared.FACT_REVIEW_PROTOCOL).encode()).hexdigest(),
              'source_evidence': str(source), 'source_evidence_sha256': sha256(source)}
    policy['observation_workers'] = shared.OBSERVATION_WORKERS
    policy.update(fact_review_protocol=fact_correctness.VERSION, fact_formula=fact_correctness.FORMULA,
                  fact_review_workers=shared.FACT_REVIEW_WORKERS,
                  fact_categories=fact_correctness.LABELS,
                  unknown_policy='uncertain and execution failures excluded from score; coverage and counts reported')
    policy.update(fact_reference='supplied question-level standard answer shared by both modalities',
                  reference_kind=reference_kind, reference_version=reference['version'],
                  observer_reference_boundary='observation sees ASR and frames only; support review sees frozen facts and supplied standard answer')
    policy.update(fact_reference='standard answer plus reasoned correctness of explanations; answer is not exhaustive',
                  observer_reference_boundary='observation remains blind to reference; correctness review sees frozen claims, media observation context and reference')
    save(out/'policy.json', policy)
    provenance = sample['provenance']
    row = {**{k: provenance[k] for k in ('source_id', 'question_id', 'video_sha256')},
           'id': sample['id'], 'video': sample['output']['video'],
           'scene_id': provenance.get('scene_id'),
           'reference': sample['input']['fact_reference']['path']}
    folder = out/'videos'/row['id']
    save(folder/'media/evidence.json', evidence)
    shared.run_video(row, evidence=evidence)
    observation = load(folder/'result.json')
    return {'metrics': score_summary(observation['summary'], settings, reference),
            'retryable_failure':any(r['status'] in ('failed','partial') for r in observation['observations']) or
                                any(f['status']=='failed' for f in observation['facts']),
            'report': str(folder/'index.html'), 'mode': 'online'}


def score_summary(summary, settings, reference):
    reference_kind = reference['kind']
    if reference_kind != 'standard_answer':
        raise ValueError('standard answer reference required')
    protocol = STANDARD_ANSWER_VERSION
    facts, alignment = summary['fact_accuracy'], summary['speech_visual_alignment']
    common = {'protocol_version': protocol, 'judge': settings['name'], 'sampling_fps': 2,
              'total_frame_limit': None, 'reference_kind': reference_kind}
    common.update(reference_version=reference['version'], verification_protocol=protocol)
    metrics = {
        'speech_visual_alignment': result(alignment['score'], n=alignment['applicable'],
            unit='score_0_to_100', reason=None if alignment['status']=='complete' else 'partial alignment observations',
            details={**common, 'completion_rate': alignment['coverage'], 'coverage': alignment['coverage'],
                     'bounds': alignment['bounds'], 'counts': alignment['counts'],
                     'not_applicable': alignment['not_applicable']})}
    for modality in ('visual', 'speech'):
        part = facts['modalities'][modality]
        detail = {'protocol_version':fact_correctness.VERSION, 'verification_protocol':fact_correctness.VERSION,
                  'scoring_version':fact_correctness.VERSION, 'correct':part['correct'],
                  'incorrect':part['incorrect'], 'category_counts':part['category_counts'],
                  'failed':part['failed'], 'formula':fact_correctness.FORMULA}
        metrics[modality+'_fact_accuracy'] = result(part['score'], n=part['facts'],
            unit='score_0_to_100', reason=None if part['status']=='complete' else 'partial or absent '+modality+' facts',
            details={**common, **detail, 'modality':modality,
                     'completion_rate':1 if part['status']=='complete' else 0,
                     'coverage':part['coverage'],
                     'judged':part['judged'], 'total_facts':part['facts'],
                     'unknown':part['unknown'], 'aggregation':'separate_modality'})
    return metrics

