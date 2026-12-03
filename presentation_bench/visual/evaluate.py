import base64
import copy
import json
import math
import mimetypes
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from presentation_bench.common.data import digest, load
from presentation_bench.common.media import probe, sha256
from presentation_bench.common.data import result
from presentation_bench.common.data import write_json
from presentation_bench.common.data import number, validate
from presentation_bench.visual import protocol as visual_quality_v3


VERSION = visual_quality_v3.VERSION


SUPPORTED_VERSIONS = {VERSION}


METRIC = 'avatar_visual_quality'


CATEGORIES = {
    'face_artifacts': '脸部异常',
    'body_hand_artifacts': '手和身体异常',
    'background_artifacts': '背景异常',
    'blur_or_detail_loss': '模糊与细节丢失',
    'compression_artifacts': '压缩失真',
    'rendering_glitches': '渲染异常',
}


REGIONS = {'face': '脸', 'hands': '手', 'body': '身体', 'background': '背景'}


SEVERITIES = {'none': '未发现异常', 'minor': '轻微', 'major': '严重', 'unassessable': '不可评估'}


PROMPT = visual_quality_v3.PROMPT


def validate_observation(value, frame_ids):
    if not isinstance(value, dict) or not isinstance(value.get('checks'), dict):
        raise ValueError('checks object required')
    if set(value['checks']) != set(CATEGORIES):
        raise ValueError('all six quality categories are required')
    allowed = set(frame_ids)
    for category, check in value['checks'].items():
        if not isinstance(check, dict) or check.get('severity') not in SEVERITIES:
            raise ValueError('invalid category severity: '+category)
        if not isinstance(check.get('reason'), str) or not check['reason'].strip():
            raise ValueError('category reason required: '+category)
        evidence = check.get('evidence')
        if not isinstance(evidence, list):
            raise ValueError('evidence list required')
        if bool(evidence) != (check['severity'] in ('minor', 'major')):
            raise ValueError('defect severity must match presence of frame evidence')
        for item in evidence:
            if not isinstance(item, dict) or item.get('region') not in {*REGIONS, 'frame'}:
                raise ValueError('invalid defect region')
            if item.get('severity') not in ('minor', 'major'):
                raise ValueError('defect severity required')
            refs = item.get('frame_ids')
            if not isinstance(refs, list) or not refs or not all(isinstance(r, str) and r in allowed for r in refs):
                raise ValueError('defect must cite supplied frame IDs')
            if not isinstance(item.get('description'), str) or not item['description'].strip():
                raise ValueError('specific visual evidence required')
        if evidence and check['severity'] != ('major' if any(e['severity'] == 'major' for e in evidence) else 'minor'):
            raise ValueError('category severity differs from its strongest defect')
    unavailable = value.get('unassessable_regions')
    if not isinstance(unavailable, list):
        raise ValueError('unassessable_regions list required')
    seen = set()
    for entry in unavailable:
        if not isinstance(entry, dict) or entry.get('region') not in REGIONS or entry['region'] in seen:
            raise ValueError('invalid/duplicate unassessable region')
        if not isinstance(entry.get('reason'), str) or not entry['reason'].strip():
            raise ValueError('unassessable region reason required')
        seen.add(entry['region'])
    if any(e['region'] in seen for c in value['checks'].values() for e in c['evidence']):
        raise ValueError('defect contradicts wholly unassessable region')
    return value


def parse_observation(value, frame_ids):
    """Move uniquely named fields to their schema location; never fill a verdict."""
    repairs = []
    if (isinstance(value, dict) and isinstance(value.get('checks'), dict)
            and set(value) <= {'checks', 'unassessable_regions', 'scope_checks', 'presenter_duplication', *CATEGORIES}):
        value = copy.deepcopy(value)
        checks = value['checks']
        containers = [value, checks] + [checks[k] for k in list(checks)
                                      if k in CATEGORIES and isinstance(checks[k], dict)]
        for container in containers:
            for key in list(container):
                if key in CATEGORIES and container is not checks:
                    if key in checks:
                        raise ValueError('duplicate quality category: '+key)
                    checks[key] = container.pop(key)
                    repairs.append('moved_'+key+'_to_checks')
                elif key == 'unassessable_regions' and container is not value:
                    if key in value:
                        raise ValueError('duplicate unassessable_regions')
                    value[key] = container.pop(key)
                    repairs.append('moved_unassessable_regions_to_top_level')
    return validate_observation(value, frame_ids), repairs


def clip_score(observation):
    """Count categories once, regardless of the number of frames/defects."""
    severities = [c['severity'] for c in observation['checks'].values()]
    if all(s == 'unassessable' for s in severities):
        return None
    major, minor = severities.count('major'), severities.count('minor')
    return 0 if major >= 2 else 25 if major else 50 if minor >= 2 else 75 if minor else 100


def plan_windows(duration, frames, seconds=5.):
    number(duration, 'duration', .001)
    number(seconds, 'window_seconds', .5, 30)
    return [{'id': f'clip_{i:04d}', 'start': i*seconds, 'end': min((i+1)*seconds, duration),
             'frame_ids': [f['id'] for f in frames if i*seconds <= f['time'] < min((i+1)*seconds, duration)]}
            for i in range(math.ceil(duration/seconds))]


def score_rows(rows, protocol):
    if protocol['version'] != VERSION:
        raise ValueError('visual quality v3 protocol required')
    if protocol.get('reference_sha256'):
        raise ValueError('visual quality v3 is reference-free')
    duration = number(protocol['duration'], 'duration', .001)
    expected_start, weighted, assessed = 0., 0., 0.
    category_seconds = {k: 0. for k in CATEGORIES}
    region_seconds = {k: 0. for k in REGIONS}
    counts = {k: {'minor': 0, 'major': 0, 'unassessable': 0} for k in CATEGORIES}
    known_count = completed = 0
    for i, row in enumerate(rows):
        number(row['start'], 'clip start', 0, duration)
        number(row['end'], 'clip end', row['start'], duration)
        if row['id'] != f'clip_{i:04d}' or abs(row['start']-expected_start) > 1e-6 or row['end'] <= row['start']:
            raise ValueError('quality windows must cover the video in order, without gaps or duplicates')
        expected_start = row['end']
        seconds = row['end']-row['start']
        observation = row.get('observation')
        if observation is None:
            continue
        validate_observation(observation, row['frame_ids'])
        visual_quality_v3.validate_scope(observation, row['frame_ids'])
        completed += 1
        value = clip_score(observation)
        if value is not None:
            weighted += value*seconds
            assessed += seconds
            known_count += 1
        unavailable = {u['region'] for u in observation['unassessable_regions']}
        for key in REGIONS:
            if key not in unavailable and value is not None:
                region_seconds[key] += seconds
        for key, check in observation['checks'].items():
            severity = check['severity']
            if severity != 'unassessable':
                category_seconds[key] += seconds
            if severity != 'none':
                counts[key][severity] += 1
    if abs(expected_start-duration) > 1e-6:
        raise ValueError('quality windows do not cover the full planned duration')
    return result(weighted/assessed if assessed else None, n=len(rows), unit='score_0_to_100',
        reason=None if assessed else 'no assessable visual quality windows', details={
            'protocol_version': protocol['version'], 'assessment': {'method': 'model', 'annotator': protocol['model']},
            'prompt_sha256': protocol['prompt_sha256'], 'window_seconds': protocol['window_seconds'],
            'sampling_hz': protocol['sampling_hz'], 'score_scope': 'assessable_categories_in_assessed_windows',
            'reference_mode': 'none',
            'evaluation_scope': 'full_frame', 'reference_policy': 'reference_free_for_all_models',
                'scope_check_counts': {scope: {status: sum(
                    bool(r.get('observation')) and r['observation']['scope_checks'][scope]['status'] == status
                    for r in rows) for status in ('checked', 'not_present', 'unassessable')}
                    for scope in visual_quality_v3.SCOPES},
            'duration_seconds': duration, 'assessed_seconds': assessed, 'duration_coverage': assessed/duration,
            'planned_windows': len(rows), 'assessed_windows': known_count, 'completed_windows': completed,
            'unknown_windows': len(rows)-known_count, 'completion_rate': completed/len(rows) if rows else 0,
            'score_bounds': [weighted/duration, (weighted+100*(duration-assessed))/duration],
            'bounds_scope': 'missing windows only; unavailable categories remain explicitly unassessed',
            'category_coverage': {k: s/duration for k, s in category_seconds.items()},
            'region_coverage': {k: s/duration for k, s in region_seconds.items()},
            'region_coverage_definition': 'duration of windows with at least some assessable region evidence / video duration',
            'category_counts': counts, 'sampling_method': 'uniform video frames at the configured sampling_hz'})


def score_sample(sample):
    protocol = sample.get('provenance', {}).get('avatar_visual_quality_protocol')
    if not protocol:
        return result(unit='score_0_to_100', reason='no avatar visual quality observations')
    if protocol['version'] not in SUPPORTED_VERSIONS or protocol['video_sha256'] != sample['provenance'].get('video_sha256'):
        raise ValueError('avatar quality protocol/video mismatch')
    rows = sample['observations'].get('avatar_visual_quality', [])
    if digest(rows) != protocol['observations_sha256']:
        raise ValueError('avatar quality observations changed')
    return score_rows(rows, protocol)


def extract_frames(video, output, hz):
    """Native-size lossless PNGs, preserving decoded PTS; no ASR/audio work."""
    info = probe(video)
    folder = output/'frames'
    folder.mkdir()
    command = [os.environ.get('BENCH_FFMPEG', 'ffmpeg'), '-hide_banner', '-nostdin', '-threads', '1',
        '-i', str(video), '-an', '-vf',
        f'select=isnan(prev_selected_t)+gte(t-prev_selected_t\\,{1/hz-1e-6}),showinfo',
        '-vsync', '0', '-threads', '1', str(folder/'frame-%06d.png')]
    done = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if done.returncode:
        raise ValueError('frame extraction failed: '+done.stderr[-1000:])
    times = [float(t) for t in re.findall(r'\bn:\s*\d+.*?\bpts_time:([\d.eE+-]+)', done.stderr)]
    files = sorted(folder.glob('frame-*.png'))
    if not files or len(times) != len(files):
        raise ValueError('decoded frame timestamps missing')
    frames = [{'id': f'f{i:05d}', 'time': t, 'path': str(p.relative_to(output)), 'sha256': sha256(p)}
              for i, (p, t) in enumerate(zip(files, times)) if 0 <= t < info['duration']]
    return {'media': info, 'frames': frames, 'timestamp_method': 'decoded_frame_pts', 'image_format': 'native_size_png'}


def _image(path):
    mime = mimetypes.guess_type(str(path))[0] or 'image/png'
    return {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,'+
            base64.b64encode(Path(path).read_bytes()).decode(), 'detail': 'high'}}


def run(video, output, model=None, base_url=None, *, sampling_hz=2., window_seconds=5.,
        sample_path=None, resume=False, workers=2):
    from presentation_bench.common.judge import Recorder
    from presentation_bench.visual.report import write_report
    number(sampling_hz, 'sampling_hz', .2, 5)
    number(window_seconds, 'window_seconds', .5, 30)
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError('workers must be 1..4')
    video, output = Path(video).resolve(), Path(output).resolve()
    model = model or os.environ.get('ARK_MODEL', 'doubao-seed-2-1-pro-260915')
    base_url = base_url or os.environ.get('ARK_BASE_URL', 'https://ark.cn-beijing.volces.com/api/v3')
    key = (os.environ.get('ARK_API_KEY') if 'ark.cn-beijing.volces.com' in base_url else None) or os.environ.get('BENCH_JUDGE_API_KEY')
    if not key:
        raise ValueError('ARK_API_KEY or BENCH_JUDGE_API_KEY required')
    protocol_version = VERSION
    prompt = PROMPT
    config = {'version': protocol_version, 'video': str(video), 'video_sha256': sha256(video), 'model': model,
              'base_url': base_url, 'sampling_hz': sampling_hz, 'window_seconds': window_seconds,
              'prompt_sha256': digest(prompt), 'reference_sha256': None,
              'reference_source': 'disabled_by_protocol', 'reference_original': None}
    sample = load(sample_path) if sample_path else {'schema_version': '1.0', 'id': video.parent.name+'_'+video.stem,
             'input': {}, 'intermediate': {}, 'output': {'video': str(video)}, 'observations': {},
             'provenance': {'video_sha256': config['video_sha256']}}
    validate(sample)
    if sample.get('provenance', {}).get('video_sha256') != config['video_sha256']:
        raise ValueError('sample does not belong to this video')
    config['input_sample_sha256'] = digest(sample)
    if output.exists():
        if not resume:
            raise ValueError('output already exists; use --resume or a new directory')
        if load(output/'config.json') != config:
            raise ValueError('resume configuration changed; use a new directory')
    else:
        output.mkdir(parents=True)
        write_json(output/'config.json', config)
    (output/'prompt.txt').write_text(prompt, encoding='utf-8')
    if (output/'manifest.json').exists():
        manifest = load(output/'manifest.json')
        for frame in manifest['frames']:
            if sha256(output/frame['path']) != frame['sha256']:
                raise ValueError('cached frame changed: '+frame['id'])
    else:
        manifest = extract_frames(video, output, sampling_hz)
        write_json(output/'manifest.json', manifest)
    protocol = {**config, 'duration': manifest['media']['duration'], 'status': 'processing',
                'manifest_sha256': digest(manifest),
                'reference_file': None}
    frozen = plan_windows(protocol['duration'], manifest['frames'], window_seconds)
    write_json(output/'windows.json', frozen)
    write_json(output/'protocol.json', protocol)
    timeout = 600 if 'aiplatform.googleapis.com' in base_url else 120
    client = Recorder(output/'requests', model, base_url, key, timeout=timeout)
    by_id = {f['id']: f for f in manifest['frames']}
    rows = [{**w, 'observation': None, 'error': 'not processed'} for w in frozen]

    def inspect(window):
        if not window['frame_ids']:
            return {**window, 'observation': None, 'error': 'no sampled frame in this window'}
        content = [{'type': 'text', 'text': json.dumps({'clip': window,
                    'frames': [{'id': i, 'time': by_id[i]['time']} for i in window['frame_ids']]}, ensure_ascii=False)}]
        content += [{'type': 'text', 'text': '整帧无参考评价：所有图片都是待评分帧；逐项检查人物、图表文字和背景，额外半透明人物必须提供严重重影证据。'}]
        for fid in window['frame_ids']:
            content += [{'type': 'text', 'text': f"{fid} @ {by_id[fid]['time']:.6f} 秒"}, _image(output/by_id[fid]['path'])]
        try:
            def parse(value):
                observation, repairs = parse_observation(value, window['frame_ids'])
                visual_quality_v3.validate_scope(observation, window['frame_ids'])
                return observation, repairs
            observation, repairs = client.request(window['id'], prompt, content, validate_response=parse)
            return {**window, 'observation': observation, 'error': None,
                    **({'format_repairs': repairs} if repairs else {})}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            return {**window, 'observation': None, 'error': str(exc).replace(key, '[REDACTED]')}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(inspect, window): i for i, window in enumerate(frozen)}
        for future in as_completed(futures):
            i = futures[future]
            rows[i] = future.result()
            write_json(output/'observations.json', rows)
            print(f"Visual quality {sum(r['error'] != 'not processed' for r in rows)}/{len(rows)}: "
                  f"{rows[i]['id']} {'ok' if rows[i]['observation'] is not None else rows[i]['error']}", flush=True)
    protocol.update(status='complete' if all(r['observation'] is not None for r in rows) else 'partial',
                    observations_sha256=digest(rows))
    annotated = copy.deepcopy(sample)
    annotated['provenance']['avatar_visual_quality_protocol'] = protocol
    annotated['observations']['avatar_visual_quality'] = rows
    metric = score_sample(annotated)
    report = {'version': protocol_version, 'video': str(video), 'protocol': protocol,
              'metrics': {METRIC: metric}, 'frames': manifest['frames'], 'windows': rows}
    write_json(output/'protocol.json', protocol)
    write_json(output/'sample.json', annotated)
    write_json(output/'metric.json', {'status': protocol['status'], 'metrics': report['metrics']})
    write_json(output/'report.json', report)
    write_report(output, report)
    print(f"Avatar visual quality: {metric['value']}; coverage={metric['details']['duration_coverage']:.1%}; "
          f"report={output/'report.html'}", flush=True)
    return report


def revalidate(source):
    source = Path(source)
    sample, manifest = load(source/'sample.json'), load(source/'manifest.json')
    protocol = sample['provenance']['avatar_visual_quality_protocol']
    if digest(manifest) != protocol['manifest_sha256']:
        raise ValueError('quality frame manifest changed')
    if sha256(protocol['video']) != protocol['video_sha256']:
        raise ValueError('quality source video changed')
    for frame in manifest['frames']:
        if sha256(source/frame['path']) != frame['sha256']:
            raise ValueError('quality evidence frame changed')
    frozen = plan_windows(protocol['duration'], manifest['frames'], protocol['window_seconds'])
    rows = sample['observations']['avatar_visual_quality']
    if [{k: r[k] for k in ('id', 'start', 'end', 'frame_ids')} for r in rows] != frozen:
        raise ValueError('quality planned windows changed')
    return {METRIC: score_sample(sample)}

