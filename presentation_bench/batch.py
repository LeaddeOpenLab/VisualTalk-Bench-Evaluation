"""Evaluate presentation videos using supplied question-level standard answers."""

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import sys
import signal
from threading import BoundedSemaphore, Event
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from presentation_bench.common.data import digest, load
from presentation_bench.execution import execute_step, save
from presentation_bench.common.media import sha256, probe
from presentation_bench.common.data import result
from presentation_bench.worker import STAGES, DEFAULT_STAGES
from presentation_bench.common.qwen_asr import DEFAULT_ALIGNER, aligner_path
from presentation_bench.runtime import WORKSPACE as ROOT, PACKAGE, MODELS, POSE_PYTHON


VERSION = 'visualbench_batch_v1'
STOP = Event()


def execute_batch_step(*args):
    return execute_step(*args, cancel_event=STOP)


def read_config(path):
    path = Path(path).resolve()
    return normalize_config(load(path), path.parent)


def normalize_config(raw, base):
    base = Path(base).resolve()
    if raw.get('version') != VERSION:
        raise ValueError('config version must be '+VERSION)
    allowed = {'version', 'sources', 'videos', 'stages', 'judge', 'avatar_judge', 'asr_model_path',
               'asr_device', 'asr_language', 'python', 'pose', 'pointing',
               'timeout_seconds', 'content_judge', 'fact_reference_kind', 'cohort_scope'}
    if set(raw)-allowed:
        raise ValueError('unknown config fields: '+str(sorted(set(raw)-allowed)))
    cfg = copy.deepcopy(raw)
    if cfg.setdefault('fact_reference_kind', 'standard_answer') != 'standard_answer':
        raise ValueError('only standard_answer references are supported')
    if cfg.setdefault('cohort_scope', 'selected_videos') != 'selected_videos':
        raise ValueError('only the explicitly listed video cohort is supported')
    def resolve(value):
        return os.path.abspath(base / value)
    documents, videos = cfg.get('sources'), cfg.get('videos')
    if not isinstance(documents, list) or not documents or not isinstance(videos, list) or not videos:
        raise ValueError('documents and videos must be nonempty arrays')
    by_doc = {}
    for doc in documents:
        sid = doc.get('id')
        if not isinstance(sid, str) or not sid or sid in by_doc:
            raise ValueError('source IDs must be nonempty and unique')
        questions = doc.get('questions')
        if not isinstance(questions, list) or not questions:
            raise ValueError('each source requires nonempty questions')
        qids = [q.get('id') for q in questions]
        if any(not isinstance(q, str) or not q for q in qids) or len(set(qids)) != len(qids):
            raise ValueError('question IDs must be nonempty and unique')
        if any(not isinstance(q.get('text'), str) or not q['text'].strip() for q in questions):
            raise ValueError('question text must be nonempty')
        by_doc[sid] = doc
    cases = set()
    for row in videos:
        allowed_row = {'model_id', 'source_id', 'question_id', 'repeat_id', 'scene_id', 'video',
                       'fact_reference', 'evidence', 'generation_status', 'error', 'language'}
        if set(row)-allowed_row:
            raise ValueError('unknown video fields: '+str(sorted(set(row)-allowed_row)))
        if row.setdefault('language', cfg.get('asr_language','zh')) not in ('auto','zh','en'):
            raise ValueError('video language must be auto, zh or en')
        if not isinstance(row.get('model_id'), str) or not row['model_id']:
            raise ValueError('model_id required for each video')
        if row.get('source_id') not in by_doc or row.get('question_id') not in {
                q['id'] for q in by_doc[row['source_id']]['questions']}:
            raise ValueError('video references an unknown source/question')
        repeat = row.setdefault('repeat_id', 1)
        if type(repeat) is not int or repeat < 1:
            raise ValueError('repeat_id must be a positive integer')
        if 'scene_id' in row and (not isinstance(row['scene_id'], str) or not row['scene_id']):
            raise ValueError('scene_id must be nonempty')
        key = (row['model_id'], row['source_id'], row['question_id'], row.get('scene_id', ''), repeat)
        if key in cases:
            raise ValueError('duplicate model/source/question/scene/repeat')
        cases.add(key)
        state = row.setdefault('generation_status', 'complete')
        if state not in ('complete', 'failed', 'missing'):
            raise ValueError('generation_status must be complete/failed/missing')
        if state == 'complete' and (not row.get('video') or not row.get('fact_reference')):
            raise ValueError('completed videos require video and fact_reference')
        for field in ('video', 'fact_reference', 'evidence'):
            if row.get(field): row[field] = resolve(row[field])
        row['id'] = 'video_'+digest(key)[:20]
    cfg.setdefault('stages', list(DEFAULT_STAGES))
    if (not isinstance(cfg['stages'], list) or not cfg['stages'] or
            len(cfg['stages']) != len(set(cfg['stages'])) or set(cfg['stages'])-set(STAGES)):
        raise ValueError('stages must be unique supported stages: '+', '.join(STAGES))
    content = cfg.setdefault('content_judge', {})
    if 'shared_content' in cfg['stages']:
        if content.get('provider') not in ('local', 'gemini') or not content.get('name') or not content.get('base_url'):
            raise ValueError('content_judge requires provider, name and base_url')
        from presentation_bench.content.facts import VERSION as FACT_PROTOCOL
        if content.setdefault('fact_review_protocol', FACT_PROTOCOL) != FACT_PROTOCOL:
            raise ValueError('current fact correctness protocol required')
        for key, default in (('fact_review_workers', 4), ('observation_workers', 1)):
            count = content.setdefault(key, default)
            if type(count) is not int or not 1 <= count <= 8:
                raise ValueError(key+' must be 1..8')
        if content.get('key_file'): content['key_file'] = resolve(content['key_file'])
    cfg.setdefault('judge', {'name': os.environ.get('BENCH_JUDGE_MODEL', 'Qwen/Qwen3-VL-8B-Instruct'),
        'base_url': os.environ.get('BENCH_JUDGE_BASE_URL', 'http://127.0.0.1:8008/v1'),
        'api_key_env': 'BENCH_JUDGE_API_KEY'})
    cfg.setdefault('avatar_judge', {'name': os.environ.get('ARK_MODEL', 'doubao-seed-2-1-pro-260915'),
        'base_url': os.environ.get('ARK_BASE_URL', 'https://ark.cn-beijing.volces.com/api/v3'),
        'api_key_env': 'ARK_API_KEY'})
    from urllib.parse import urlparse
    for key in ('judge', 'avatar_judge'):
        judge = cfg[key]
        if set(judge)-{'name','base_url','api_key_env','key_file'} or not judge.get('name') or not judge.get('base_url'):
            raise ValueError(key+' requires name/base_url; credentials use api_key_env')
        if judge.get('key_file'): judge['key_file'] = resolve(judge['key_file'])
    for judge in (content, cfg['judge'], cfg['avatar_judge']):
        if judge.get('key_file') or judge.get('provider') == 'gemini':
            endpoint = urlparse(judge['base_url'])
            if endpoint.scheme != 'https' or endpoint.hostname != 'aiplatform.googleapis.com':
                raise ValueError('Gemini/key_file requires the official Vertex HTTPS endpoint')
    for key, default in {'python':sys.executable,
                         'asr_model_path':DEFAULT_ALIGNER}.items():
        cfg[key] = resolve(cfg.get(key, str(default)))
    cfg['asr_model_path'] = str(aligner_path(cfg['asr_model_path']))
    cfg.setdefault('asr_device', 'cpu')
    if cfg.setdefault('asr_language', 'zh') not in ('auto', 'zh', 'en'):
        raise ValueError('asr_language must be auto, zh or en')
    from presentation_bench.common.data import number
    number(cfg.setdefault('timeout_seconds', 7200), 'timeout_seconds', 1)
    pointing = cfg.setdefault('pointing', {})
    if set(pointing)-{'sampling_hz'}:
        raise ValueError('pointing supports sampling_hz only')
    number(pointing.setdefault('sampling_hz', 5.), 'pointing sampling_hz', .2, 25)
    settings = cfg.setdefault('pose', {})
    if set(settings)-{'python', 'model_path', 'fps', 'min_visibility'}:
        raise ValueError('pose supports python, model_path, fps and min_visibility')
    settings['python'] = resolve(settings.get('python', str(POSE_PYTHON)))
    settings['model_path'] = resolve(settings.get('model_path', str(MODELS/'pose_landmarker_lite.task')))
    number(settings.setdefault('fps', 15.), 'pose fps', .000001, 60)
    number(settings.setdefault('min_visibility', .5), 'pose min_visibility', 0, 1)
    return cfg


def prepare(cfg):
    """Bind each submitted video to its question and frozen standard answer."""
    from presentation_bench.content.references import load_reference, validate_question_answer
    from presentation_bench.common.assets import model_assets
    from presentation_bench.common.asr import current_evidence
    files, samples, answers = {}, {}, {}
    def pin(path):
        files[str(path)] = sha256(path)
    questions = {d['id']: {q['id']:q['text'] for q in d['questions']} for d in cfg['sources']}
    for row in cfg['videos']:
        if row['generation_status'] != 'complete': continue
        pin(row['video'])
        if probe(row['video'])['duration'] <= 0:
            raise ValueError('empty video: '+row['video'])
        pin(row['fact_reference'])
        passages, reference = load_reference(row['fact_reference'], files[row['video']])
        if (reference['source_id'], reference['question_id']) != (row['source_id'], row['question_id']):
            raise ValueError('standard answer belongs to a different source/question')
        validate_question_answer(reference, questions[row['source_id']][row['question_id']], answers)
        if row.get('evidence'):
            pin(row['evidence'])
            evidence = load(row['evidence']); base = Path(row['evidence']).parent
            if set(cfg['stages']) & {'shared_content','pointing'} and not current_evidence(
                    evidence, cfg['asr_model_path'], row.get('language',cfg['asr_language'])):
                raise ValueError('supplied evidence ASR/alignment model identity changed or missing; prepare fresh evidence in a new run directory')
            pin(base/evidence['audio'])
            for frame in evidence['frames']: pin(base/frame['path'])
        samples[row['id']] = {'schema_version':'1.0', 'id':row['id'], 'language':row.get('language',cfg['asr_language']),
            'input': {'source_passages':passages, 'fact_reference':reference,
                      'question':questions[row['source_id']][row['question_id']]},
            'output': {'video':row['video']}, 'observations': {},
            'provenance': {'video_sha256':files[row['video']], **{k:row[k] for k in
                ('model_id','source_id','question_id','repeat_id','scene_id') if k in row}}}
    for path in sorted(PACKAGE.rglob('*.py')): pin(path)
    assets = model_assets(cfg, cfg['stages']) if samples else {}
    return {'version':VERSION, 'config':cfg, 'files':files, 'model_assets':assets}, samples


class MetricSlots:
    """Batch-wide resource limits, shared by all video coordinators."""
    def __init__(self, cfg):
        self.groups = {'pointing':'judge', 'media':'media', 'avatar_quality':'avatar', 'jerk':'pose'}
        self.groups['shared_content'] = 'content'
        if cfg.get('content_judge', {}).get('base_url') == cfg['judge']['base_url']:
            self.groups['shared_content'] = 'judge'
        if cfg['avatar_judge']['base_url'] == cfg['judge']['base_url']:
            self.groups['avatar_quality'] = 'judge'
        self.slots = {name: BoundedSemaphore(count) for name, count in
                      {'judge': 2, 'avatar': 2, 'pose': 1, 'media': 1, 'content': 2, 'other': 2}.items()}

    @contextmanager
    def hold(self, stage):
        slot = self.slots[self.groups.get(stage, 'other')]
        while not slot.acquire(timeout=.2):
            if STOP.is_set(): raise KeyboardInterrupt('batch interrupted')
        try:
            if STOP.is_set(): raise KeyboardInterrupt('batch interrupted')
            yield
        finally:
            slot.release()


def evaluate_video(row, cfg, out, execute=execute_batch_step, *, slots=None):
    report = {k: row[k] for k in ('id', 'model_id', 'source_id', 'question_id', 'repeat_id', 'generation_status')}
    if row.get('scene_id'): report['scene_id'] = row['scene_id']
    effective_language = row.get('language',cfg.get('asr_language','zh'))
    cfg = {**cfg,'asr_language':effective_language}
    report.update(video=row.get('video'), language=effective_language, metrics={}, stages={})
    folder = out/'videos'/row['id']; folder.mkdir(parents=True, exist_ok=True)
    sample_path = out/'inputs'/row['id']/'sample.json'
    slots = slots or MetricSlots(cfg)
    evidence, media_error = row.get('evidence'), None
    def step(stage, stage_evidence):
        payload = {'stage': stage, 'settings': cfg, 'sample': str(sample_path), 'evidence': stage_evidence,
                   }
        python = cfg['pose']['python'] if stage == 'jerk' else cfg['python']
        with slots.hold(stage):
            print(f'[{row["model_id"]} / {row["source_id"]} / {row["question_id"]}] {stage}', flush=True)
            value, cached = execute(folder/stage, 'video_batch', payload, cfg['timeout_seconds'], python)
        state = {'status': 'complete', 'cached': cached, 'report': value.get('report'),
                 'mode': value.get('mode', 'online')}
        if value.get('retryable_failure'):
            state.update(status='failed',reason='partial evaluation contains request failures; resume retries this stage')
        return value, state

    needs_media = set(cfg['stages']) & {'shared_content', 'pointing'} if row['generation_status'] == 'complete' else set()
    if needs_media:
        try:
            value, state = step('media', evidence)
            evidence = value['evidence']
            report['stages']['media'] = state
        except Exception as exc:
            media_error = str(exc)
            report['stages']['media'] = {'status': 'failed', 'reason': media_error}
        save(folder/'report.json', report)

    def metric(stage, stage_evidence):
        if STOP.is_set(): raise KeyboardInterrupt('batch interrupted')
        try:
            if row['generation_status'] != 'complete':
                raise MissingInput('generation '+row['generation_status']+': '+row.get('error', 'no completed video'))
            if stage in needs_media and media_error:
                raise RuntimeError('media preparation failed: '+media_error)
            value, state = step(stage, stage_evidence)
            metrics = value['metrics']
            if set(metrics) != set(STAGES[stage]): raise ValueError('worker metric keys mismatch')
        except Exception as exc:
            status = 'missing_input' if isinstance(exc, MissingInput) else 'failed'
            state = {'status': status, 'reason': str(exc)}
            metrics = {name: result(reason=str(exc),
                unit='image_width/s^3' if name=='jerk' else 'score_0_to_100',
                direction='lower' if name=='jerk' else 'higher',
                details={'execution_status': status, **({'role':'supplementary','score_scope':'known_segments'} if name=='pointing_rate' else {})}) for name in STAGES[stage]}
        return state, metrics

    with ThreadPoolExecutor(max_workers=len(cfg['stages'])) as pool:
        jobs = {}
        media_seen = False
        for stage in cfg['stages']:
            media_seen = media_seen or stage in needs_media
            # Preserve serial-run payloads so successful stages remain reusable.
            stage_evidence = evidence if media_seen else row.get('evidence')
            jobs[pool.submit(metric, stage, stage_evidence)] = stage
        for job in as_completed(jobs):
            stage = jobs[job]
            state, metrics = job.result()
            report['stages'][stage] = state
            report['metrics'].update(metrics)
            # Only this coordinator writes the combined report.
            save(folder/'report.json', report)
    return report


class MissingInput(ValueError):
    pass


def run(cfg, output, *, workers=1, resume=False, dry_run=False, execute=None):
    STOP.clear()
    snapshot, samples = prepare(cfg)
    if dry_run:
        return {'status': 'dry_run', 'sources': len(cfg['sources']), 'videos': len(cfg['videos']),
                'stages': cfg['stages'], 'models': sorted({r['model_id'] for r in cfg['videos']})}
    out = Path(output).resolve()
    if out.exists() and not resume: raise ValueError('output exists; use --resume or a new directory')
    if resume and not (out/'experiment.json').exists(): raise ValueError('no batch to resume')
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.lock').open('w') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise ValueError('this batch is already running') from None
        if (out/'experiment.json').exists() and load(out/'experiment.json') != snapshot:
            raise ValueError('inputs/config/code changed; use a new output directory')
        save(out/'experiment.json', snapshot)
        save(out/'input_manifest.json', {k: cfg[k] for k in ('sources', 'videos', 'cohort_scope')})
        for sid, sample in samples.items(): save(out/'inputs'/sid/'sample.json', sample)
        save(out/'run_status.json', {'status': 'running', 'completed_videos': 0, 'total_videos': len(cfg['videos'])})
        reports = []
        try:
            slots = MetricSlots(cfg)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                options={'execute':execute} if execute is not None else {}
                jobs = [pool.submit(evaluate_video, row, cfg, out, slots=slots, **options) for row in cfg['videos']]
                for job in as_completed(jobs):
                    reports.append(job.result())
                    save(out/'run_status.json', {'status': 'running', 'completed_videos': len(reports), 'total_videos': len(jobs)})
                    from presentation_bench.reporting import summarize, write_reports
                    summary, errors = summarize(reports, cfg)
                    write_reports(out, {'version': VERSION, 'status': 'running', 'reports': reports,
                                       'summary': summary, 'aggregation_errors': errors})
            reports.sort(key=lambda r: (r['model_id'], r['source_id'], r['question_id'], r['repeat_id']))
            from presentation_bench.reporting import summarize, write_reports
            summary, errors = summarize(reports, cfg)
            failed = sum(s['status'] == 'failed' for r in reports for s in r['stages'].values())
            gaps = sum(m['status'] != 'ok' for r in reports for m in r['metrics'].values()
                       if m['details'].get('role') not in ('diagnostic','supplementary'))
            incomplete = any(m['complete_cases'] < m['expected_cases'] for values in summary.values()
                             for m in values.values() if m.get('role') not in ('diagnostic','supplementary') and m.get('score_scope')!='known_segments')
            status = 'failed' if failed or errors else 'complete_with_gaps' if gaps or incomplete else 'complete'
            value = {'version': VERSION, 'status': status, 'reports': reports, 'summary': summary, 'aggregation_errors': errors}
            write_reports(out, value)
            status_record = {'status': status, 'completed_videos': len(reports), 'total_videos': len(reports),
                             'failed_stages': failed, 'unscored_metrics': gaps, 'aggregation_errors': errors,
                             'cached_stages': sum(bool(s.get('cached')) for r in reports for s in r['stages'].values()),
                             'report': str(out/'index.html')}
            save(out/'run_status.json', status_record)
            return status_record
        except BaseException as exc:
            save(out/'run_status.json', {'status': 'failed', 'error': str(exc)})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='configuration from visualbench-prepare')
    parser.add_argument('--output', type=Path, help='defaults to a timestamped results directory')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.workers <= 8: parser.error('--workers must be 1..8')
    if args.resume and args.output is None: parser.error('--resume requires the previous --output directory')
    if not args.resume and not args.config: parser.error('--config required')
    if args.output is None:
        from datetime import datetime, timezone
        args.output = ROOT/'results'/datetime.now(timezone.utc).strftime('video_batch_%Y%m%d_%H%M%S_%f')
    previous = {}
    def interrupt(signum, frame):
        STOP.set()
        raise KeyboardInterrupt('batch interrupted')
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.signal(sig, interrupt)
    try:
        if args.config:
            cfg = read_config(args.config)
        elif args.resume:
            cfg = load(args.output/'experiment.json')['config']
        if not args.dry_run: print('Output: '+str(args.output.resolve()), flush=True)
        status = run(cfg, args.output, workers=args.workers, resume=args.resume, dry_run=args.dry_run)
        print(json.dumps(status, ensure_ascii=False), flush=True)
        return 1 if status['status'] == 'failed' else 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print('batch error: '+str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('Batch interrupted; completed stages can be resumed with --resume.', file=sys.stderr)
        return 130
    finally:
        for sig, handler in previous.items(): signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
