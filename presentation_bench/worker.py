"""Prepare video/audio and run content, pointing, visual-quality and Jerk evaluation."""

import os
from pathlib import Path
from urllib.parse import urlparse
from presentation_bench.common.data import load
from presentation_bench.common.data import bound_sample
from presentation_bench.common.data import result


STAGES = {
    'shared_content': ['visual_fact_accuracy', 'speech_fact_accuracy', 'speech_visual_alignment'],
    'pointing': ['pointing_accuracy_b', 'pointing_rate'],
    'avatar_quality': ['avatar_visual_quality'],
    'jerk': ['jerk'],
}
DEFAULT_STAGES = list(STAGES)


def pointing_unknown_causes(segments):
    counts = {}
    for segment in segments:
        if segment['B']['status']!='unknown':continue
        matching = segment['B'].get('target_matching', [])
        if matching:
            causes = {r['match_status'] for r in matching}
            cause = next((c for c in ('ambiguous','role_uncertain','body_not_found') if c in causes), 'target_unlocated')
        elif segment.get('kind')=='unknown' and not segment.get('located_target_frames'):cause='speech_target_ambiguous'
        elif segment.get('located_target_frames')==0:cause='target_unlocated'
        elif segment['B'].get('evidence_check'):
            relations={r['relation'] for r in segment['B']['evidence_check']}
            cause=('conflicting_objects' if 'wrong_object' in relations and
                   relations & {'on_target','adjacent_blank'} else 'positive_evidence_unconfirmed')
        else:cause='gesture_uncertain'
        counts[cause]=counts.get(cause,0)+1
    return counts


def configure_judge(judge):
    host = urlparse(judge['base_url']).hostname
    if host in ('localhost', '127.0.0.1', '::1'):
        os.environ['BENCH_JUDGE_API_KEY'] = 'local-only'
    else:
        key = os.environ.get(judge.get('api_key_env', 'BENCH_JUDGE_API_KEY'))
        if not key and judge.get('key_file'):
            parsed = urlparse(judge['base_url'])
            if parsed.scheme != 'https' or parsed.hostname != 'aiplatform.googleapis.com':
                raise ValueError('judge key_file requires the official Vertex endpoint')
            key = load(judge['key_file'])['api_key']
        if not key:
            raise ValueError('missing API key environment variable: '+judge.get('api_key_env', 'BENCH_JUDGE_API_KEY'))
        os.environ['BENCH_JUDGE_API_KEY'] = key


def pointing_metrics(observation, config):
    if observation.get('primary_branch') != 'B':
        raise ValueError('current B pointing observations required')
    weights = observation['score_weights']
    counts = {state: sum(s['B']['status'] == state for s in observation['speech_segments'])
              for state in ('hit', 'near', 'miss', 'unknown', 'not_pointing', 'not_applicable')}
    known = sum(counts[k] for k in weights)
    n = known + counts['unknown']
    earned = sum(counts[k]*weights[k] for k in weights)
    unknown_rate=counts['unknown']/n if n else None
    score = result(100*earned/known if known else None, n=n, unit='score_0_to_100',
        reason=('non-indicating segments reported separately in Pointing Rate' if counts['not_pointing']
                else 'partial pointing quality; unknown segments remain' if counts['unknown'] else None),
        details={'counts':counts, 'coverage':known/n if n else None,
            'unknown_rate':unknown_rate, 'known_segments':known,
            'unknown_policy':'report_only_no_gate',
            'unknown_reason_counts':pointing_unknown_causes(observation['speech_segments']),
            'completion_rate':known/(n+counts['not_pointing']) if n+counts['not_pointing'] else 0,
            'unindicated_segments':counts['not_pointing'],
            'unindicated_policy':'reported_in_pointing_rate',
            'total_speech_segments':len(observation['speech_segments']), 'score_weights':weights,
            'bounds':[100*earned/n, 100*(earned+counts['unknown'])/n] if n else None,
            'score_scope':'known_segments',
            'primary_branch':'B', 'role':'primary',
            'protocol_version':observation['version'], 'judge':config['model'],
            'sampling_hz':observation['sampling_hz'], 'unit_of_analysis':'speech_target_segment'})
    eligible = known + counts['not_pointing']
    rate = result(100*known/eligible if eligible else None, n=eligible, unit='score_0_to_100', direction='descriptive',
        reason=None if eligible else 'no uniquely located targets with assessable gestures',
        details={'role':'supplementary', 'protocol_version':observation['version'],
            'scoring_version':'pointing_rate_v1', 'judge':config['model'],
            'sampling_hz':observation['sampling_hz'], 'unit_of_analysis':'speech_target_segment',
            'score_scope':'known_segments', 'unknown_policy':'report_only_no_gate',
            'formula':'100 * (hit + near + miss) / (hit + near + miss + not_pointing)',
            'eligibility':'speech-derived target uniquely located before gesture judgment; gesture assessable',
            'counts':counts, 'indicating_segments':known, 'known_segments':known, 'eligible_segments':eligible,
            'not_pointing_segments':counts['not_pointing'],
            'excluded_unknown':counts['unknown'], 'excluded_not_applicable':counts['not_applicable'],
            'completion_rate':1, 'frequency_only':True, 'higher_is_not_necessarily_better':True})
    return {'pointing_accuracy_b': score, 'pointing_rate': rate}


def prepare_media(source, payload, folder):
    import math
    from presentation_bench.common.judge import verify_evidence
    from presentation_bench.common.asr import transcribe_utterances
    from presentation_bench.common.asr import current_evidence
    from presentation_bench.common.media import extract, probe
    from presentation_bench.common.data import write_json
    from presentation_bench.common.media import windows
    cfg = payload['settings']
    if payload.get('evidence'):
        ep = Path(payload['evidence'])
        evidence = load(ep)
        verify_evidence(source, evidence, ep.parent)
        evidence['audio'] = str((ep.parent/evidence['audio']).resolve())
        for frame in evidence['frames']:
            frame['path'] = str((ep.parent/frame['path']).resolve())
        ep = folder/'evidence.json'
        write_json(ep, evidence)
    else:
        count = math.ceil(probe(source['output']['video'])['duration']/.1)+2
        extract(source['output']['video'], folder/'media', interval=.1,
                max_frames=count, decode_check=True, frame_width=1280, include_last_frame=True)
        ep = folder/'media/evidence.json'
        evidence = load(ep)
    if payload.get('evidence') and not current_evidence(evidence,cfg['asr_model_path'],cfg.get('asr_language','zh')):
        raise ValueError('supplied evidence alignment identity changed; prepare fresh evidence in a new run directory')
    if not current_evidence(evidence,cfg['asr_model_path'],cfg.get('asr_language','zh')):
        evidence = transcribe_utterances(ep, cfg['asr_model_path'], cfg['asr_device'])
    verify_evidence(source, evidence, ep.parent)
    windows(evidence)
    return {'evidence': str(ep), 'metrics': {}}


def run(_stage, payload, folder):
    folder = Path(folder)
    stage, cfg = payload['stage'], payload['settings']
    os.environ['BENCH_ASR_LANGUAGE'] = cfg.get('asr_language', 'zh')
    if cfg.get('asr_model_path'):os.environ['BENCH_ASR_MODEL_PATH'] = cfg['asr_model_path']
    sample = bound_sample(payload['sample'])
    retryable_failure=False
    if stage == 'media':
        return prepare_media(sample, payload, folder)
    out = folder/'evaluation'
    if stage == 'shared_content':
        from presentation_bench.content.evaluate import run as measure
        content_judge = cfg['content_judge']
        if content_judge.get('provider') == 'gemini':
            key_env = content_judge.get('api_key_env', 'VERTEX_API_KEY')
            if os.environ.get(key_env):
                os.environ['VERTEX_API_KEY'] = os.environ[key_env]
        else:
            configure_judge(content_judge)
        return measure(sample, payload['evidence'], content_judge, out)
    if stage == 'pointing':
        from presentation_bench.pointing.evaluate import run as measure
        from presentation_bench.common.data import write_json
        configure_judge(cfg['judge'])
        evidence_path = payload.get('evidence')
        observation = measure(sample['output']['video'], out, cfg['judge']['name'], cfg['judge']['base_url'],
            sampling_hz=cfg['pointing']['sampling_hz'], evidence_path=evidence_path,
            asr_model=Path(cfg['asr_model_path']))
        metrics = pointing_metrics(observation, load(out/'config.json'))
        report = load(out/'report_location.json')['report']
    elif stage == 'avatar_quality':
        from presentation_bench.visual.evaluate import run as measure
        configure_judge(cfg['avatar_judge'])
        measure(sample['output']['video'], out, cfg['avatar_judge']['name'], cfg['avatar_judge']['base_url'],
                sample_path=payload['sample'], workers=1)
        from presentation_bench.visual.evaluate import score_sample
        quality_sample=load(out/'sample.json')
        metrics = {'avatar_visual_quality': score_sample(quality_sample)}
        retryable_failure=any(r.get('error') and r.get('observation') is None
                              for r in quality_sample['observations'].get('avatar_visual_quality',[]))
        report = str(out/'report.html')
    elif stage == 'jerk':
        from presentation_bench.motion.evaluate import run as measure
        settings = cfg['pose']
        metric = measure(payload['sample'], out, Path(settings['model_path']),
                         settings['fps'], settings['min_visibility'])
        metrics = {'jerk':metric}
        report = str(out/'report.html')
    else:
        raise ValueError('unknown video batch stage: '+stage)
    return {'metrics': {k: metrics[k] for k in STAGES[stage]}, 'report': report, 'mode': 'online',
            'retryable_failure':retryable_failure}


def main():
    import argparse
    from presentation_bench.execution import save
    parser = argparse.ArgumentParser(description='Internal isolated video evaluation worker')
    parser.add_argument('--worker', required=True, choices=['video_batch'])
    parser.add_argument('--payload', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    save(args.output/'result.json', run(args.worker, load(args.payload), args.output))


if __name__ == '__main__':
    main()
