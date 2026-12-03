import math
from presentation_bench.common.data import digest
from presentation_bench.common.data import result


VERSION = 'lip_sync_pass_rate_v1'


METRIC = 'lip_sync_quality'


DEFAULT_RULES = {
    'version': VERSION, 'name': 'visualbench_lip_sync_v1',
    'window_seconds': 5.0, 'max_abs_offset_ms': 120.0,
    'min_sync_c': 3.0, 'max_zero_offset_distance': 12.0,
    'mouth_range_threshold': 0.005, 'max_frozen_speech_fraction': 0.2,
    'min_observed_speech_seconds': 0.6,
    'mouth_check': 'positive_freeze_evidence_only',
}


def validate_rules(rules):
    if rules.get('version') != VERSION:
        raise ValueError('unsupported lip sync rules')
    if rules.get('mouth_check') != 'positive_freeze_evidence_only':
        raise ValueError('unsupported mouth-check policy')
    for key in ('window_seconds', 'max_abs_offset_ms', 'min_sync_c', 'max_zero_offset_distance',
                'mouth_range_threshold', 'max_frozen_speech_fraction', 'min_observed_speech_seconds'):
        value = rules.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('invalid lip sync rule: ' + key)
    if rules['window_seconds'] <= 0 or rules['min_observed_speech_seconds'] <= 0:
        raise ValueError('positive window lengths required')
    if rules['max_abs_offset_ms'] >= 600 or rules['max_frozen_speech_fraction'] > 1:
        raise ValueError('rule exceeds search/fraction range')
    return rules


def classify(row, rules):
    validate_rules(rules)
    if row['observed_speech_seconds'] < rules['min_observed_speech_seconds']:
        return 'unassessable', ['insufficient_visible_speech']
    for key in ('sync_c', 'zero_offset_distance', 'offset_ms'):
        if not isinstance(row.get(key), (float, int)) or not math.isfinite(row[key]):
            raise ValueError('nonfinite lip sync observation: ' + key)
    frozen = row['frozen_speech_fraction']
    if frozen is not None and (not isinstance(frozen, (float, int)) or not math.isfinite(frozen) or not 0 <= frozen <= 1):
        raise ValueError('invalid frozen speech fraction')
    checks = {
        'weak_audio_mouth_match': row['sync_c'] < rules['min_sync_c'],
        'poor_original_alignment': row['zero_offset_distance'] > rules['max_zero_offset_distance'],
        'timing_offset': abs(row['offset_ms']) > rules['max_abs_offset_ms'],
        'mouth_motion_frozen': (row['frozen_speech_fraction'] is not None and
                                row['frozen_speech_fraction'] > rules['max_frozen_speech_fraction']),
    }
    reasons = [name for name, failed in checks.items() if failed]
    return ('fail' if reasons else 'pass'), reasons


def observe_windows(speech, openings, track_data, duration, rules):
    """Partition the original timeline once; unknown speech stays in denominator.

    Each distance row represents a five-frame input, assigned to its center frame.
    Concurrent face tracks are unassessable, never resolved by picking a good score.
    """
    import numpy as np
    validate_rules(rules)
    fps = 25
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('positive finite video duration required')
    n = math.ceil(duration * fps)
    speech = np.asarray(speech, dtype=bool)
    openings = np.asarray(openings, dtype=float)
    if len(speech) != n or len(openings) != n:
        raise ValueError('speech/mouth observations must cover the full timeline')
    distances = np.full((n, 31), np.nan)
    owners = np.zeros(n, dtype=int)
    for track in track_data:
        d = np.asarray(track['distances'], dtype=float)
        if d.ndim != 2 or d.shape[1] != 31 or not np.isfinite(d).all():
            raise ValueError('invalid SyncNet distance matrix')
        if track['first_frame'] < 0:
            raise ValueError('negative track timestamp')
        # Upstream pads audio embeddings at the boundaries. Exclude those padded
        # candidates rather than letting synthetic zeros affect the confidence.
        valid = (np.arange(len(d))[:, None] + np.arange(-15, 16)[None, :])
        d = np.where((valid >= 0) & (valid < len(d)), d, np.nan)
        ids = track['first_frame'] + np.arange(len(d)) + 2
        keep = ids < n
        distances[ids[keep]] = d[keep]
        owners[ids[keep]] += 1
    visible = np.isfinite(openings)
    known = (owners == 1) & np.isfinite(distances[:, 15])
    weights = np.minimum(1/fps, np.maximum(0., duration - np.arange(n)/fps))
    mouth_ranges = np.full(n, np.nan)
    # One second of nearby mouth motion, with sufficient actual landmark frames.
    for i in np.flatnonzero(visible):
        values = openings[max(0, i-12):min(n, i+13)]
        values = values[np.isfinite(values)]
        if len(values) >= 15:
            mouth_ranges[i] = np.percentile(values, 95) - np.percentile(values, 5)
    rows = []
    count = max(1, round(duration / rules['window_seconds']))
    for index, ids in enumerate(np.array_split(np.arange(n), count)):
        active = ids[speech[ids]]
        measured = active[known[active]]
        motion_ids = measured[np.isfinite(mouth_ranges[measured])]
        row = {'id': f'clip_{index:04d}', 'start': float(ids[0]/fps),
               'end': float(min(duration, (ids[-1]+1)/fps)),
               'speech_seconds': float(weights[active].sum()),
               'observed_speech_seconds': float(weights[measured].sum()),
               'mouth_observed_seconds': float(weights[motion_ids].sum()),
               'sync_c': None, 'sync_d': None, 'zero_offset_distance': None,
               'offset_ms': None, 'frozen_speech_fraction': None,
               'mouth_ranges': mouth_ranges[motion_ids].tolist(),
               'speech_weights': weights[motion_ids].tolist()}
        if len(measured):
            selected = distances[measured]
            valid = np.isfinite(selected)
            denominator = (valid * weights[measured, None]).sum(axis=0)
            average = np.divide((np.nan_to_num(selected) * weights[measured, None]).sum(axis=0),
                                denominator, out=np.full(31, np.nan), where=denominator > 0)
            # A candidate supported by too little audio cannot win against
            # well-observed zero lag merely because it has fewer comparisons.
            average[denominator < min(rules['min_observed_speech_seconds'], denominator[15])] = np.nan
            best = int(np.nanargmin(average))
            row.update(sync_c=float(np.nanmedian(average)-average[best]), sync_d=float(average[best]),
                       zero_offset_distance=float(average[15]), offset_ms=(15-best)*40)
            if row['mouth_observed_seconds'] >= rules['min_observed_speech_seconds']:
                row['frozen_speech_fraction'] = float(weights[motion_ids][mouth_ranges[motion_ids] < rules['mouth_range_threshold']].sum()/weights[motion_ids].sum())
        if not len(active):
            row.update(status='no_speech', reasons=[])
        else:
            status, reasons = classify(row, rules)
            row.update(status=status, reasons=reasons)
        rows.append(row)
    return rows


def score_rows(rows, protocol):
    rules = validate_rules(protocol['rules'])
    total = passed = failed = known = 0.
    for row in rows:
        s, measured = row['speech_seconds'], row['observed_speech_seconds']
        if not all(isinstance(x, (float, int)) and math.isfinite(x) for x in (s, measured)) or not 0 <= measured <= s+1e-7:
            raise ValueError('invalid speech accounting')
        if row['end'] <= row['start'] or s > row['end']-row['start']+1e-7:
            raise ValueError('speech exceeds window')
        total += s
        if not s:
            continue
        status, reasons = classify(row, rules)
        if status != row['status'] or reasons != row['reasons']:
            raise ValueError('lip sync verdict differs from frozen rules')
        if status == 'pass':
            passed += measured
            known += measured
        elif status == 'fail':
            failed += measured
            known += measured
    unknown = max(0., total-known)
    value = 100*passed/total if total else 0.
    return result(value, n=len(rows), unit='score_0_to_100', details={
        'protocol_version': VERSION, 'rules_sha256': digest(rules),
        'measurement_signature': digest({k: protocol.get(k) for k in
            ('syncnet_model_sha256', 'face_model_sha256', 'vad_model_sha256')})
            if protocol.get('syncnet_model_sha256') else None,
        'assessment': {'method': 'model', 'annotator': 'syncnet+silero+mediapipe'},
        'speech_seconds': total, 'passed_seconds': passed, 'failed_seconds': failed,
        'unassessable_seconds': unknown, 'duration_coverage': known/total if total else 0.,
        'mouth_motion_coverage': sum(r.get('mouth_observed_seconds', 0.) for r in rows)/total if total else 0.,
        'mouth_check_policy': 'confirmed freezing can fail a segment; unavailable landmarks do not erase measured audio-visual matching',
        'score_bounds': [value, 100*(passed+unknown)/total if total else 0.],
        'score_scope': 'confirmed-pass lower bound over all speech; silence never earns credit',
        'no_speech': not bool(total), 'window_seconds': rules['window_seconds'],
    })


def score_sample(sample):
    protocol = sample.get('provenance', {}).get('lip_sync_protocol')
    if not protocol:
        return result(unit='score_0_to_100', reason='no lip sync observations')
    rows = sample['observations'].get('lip_sync', [])
    if protocol.get('version') != VERSION or protocol['video_sha256'] != sample['provenance'].get('video_sha256'):
        raise ValueError('lip sync protocol/video mismatch')
    if digest(rows) != protocol['observations_sha256']:
        raise ValueError('lip sync observations changed')
    return score_rows(rows, protocol)

