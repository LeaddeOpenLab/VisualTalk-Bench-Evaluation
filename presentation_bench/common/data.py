import hashlib
import json
from pathlib import Path
import math


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def result(value=None, *, n=0, unit="ratio", direction="higher", details=None, reason=None):
    return dict(status="ok" if value is not None else "skipped", value=value,
                n=n, unit=unit, direction=direction, details=details or {}, reason=reason)


def number(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name}: expected finite number")
    if low is not None and value < low or high is not None and value > high:
        raise ValueError(f"{name}: out of range")
    return value


def unique(items, name):
    ids = [item["id"] for item in items]
    if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{name}: IDs must be nonempty and unique")
    return set(ids)


def validate(sample):
    """Validate the internal video envelope; metric modules validate observations."""
    if sample.get('schema_version') != '1.0':
        raise ValueError('schema_version must be 1.0')
    if not isinstance(sample.get('id'), str) or not sample['id']:
        raise ValueError('id must be nonempty')
    for key in ('input', 'output', 'observations', 'provenance'):
        if not isinstance(sample.get(key), dict):
            raise ValueError(key+' must be an object')
    if not isinstance(sample['output'].get('video'), str) or not sample['output']['video']:
        raise ValueError('video path required')
    unique(sample['input'].get('source_passages', []), 'source_passages')
    return sample


def bound_sample(path):
    from presentation_bench.common.media import sha256
    sample = validate(load(path))
    video = Path(sample['output']['video'])
    if not video.is_absolute():
        video = Path(path).parent / video
    sample['output']['video'] = str(video.resolve())
    if sha256(video) != sample.get('provenance', {}).get('video_sha256'):
        raise ValueError('sample/video SHA-256 mismatch: '+str(path))
    return sample

