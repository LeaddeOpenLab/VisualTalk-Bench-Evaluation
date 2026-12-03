"""Standalone lip-sync evaluation using native-timeline SyncNet observations."""

import copy
import math
from pathlib import Path
import subprocess
import time
from presentation_bench.common.data import digest, load
from presentation_bench.lip.scoring import VERSION, METRIC, DEFAULT_RULES, observe_windows, score_sample, validate_rules
from presentation_bench.common.media import probe, sha256
from presentation_bench.common.data import write_json
from presentation_bench.lip.syncnet import source, run_sync
from presentation_bench.runtime import PACKAGE, MODELS, CACHE, MOUTH_PYTHON


DEFAULT_FACE_MODEL = MODELS/'face_landmarker.task'
DEFAULT_MOUTH_PYTHON = MOUTH_PYTHON
DEFAULT_VAD_MODEL = MODELS/'silero_vad.onnx'
NATIVE_VERSIONS = {'upstream-syncnet-native-timeline-v2'}


def speech_frames(audio, model_path, duration):
    """Silero ONNX at 16 kHz, 32 ms hops; return original 25-fps frame labels."""
    import numpy as np
    import onnxruntime as ort
    from scipy.io import wavfile
    rate, samples = wavfile.read(audio)
    if rate != 16000 or samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError('VAD requires mono 16kHz PCM16 audio')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    model = ort.InferenceSession(str(model_path), sess_options=opts, providers=['CPUExecutionProvider'])
    state, context = np.zeros((2, 1, 128), np.float32), np.zeros((1, 64), np.float32)
    probabilities = []
    for first in range(0, len(samples), 512):
        chunk = np.zeros((1, 512), np.float32)
        piece = samples[first:first+512].astype(np.float32)/32768
        chunk[0, :len(piece)] = piece
        combined = np.concatenate((context, chunk), axis=1)
        probability, state = model.run(None, {'input': combined, 'state': state, 'sr': np.asarray(16000, np.int64)})
        context = combined[:, -64:]
        probabilities.append(float(probability.ravel()[0]))
    active = np.asarray(probabilities) >= 0.5
    # Bridge only short gaps and suppress isolated clicks; keep natural pauses out.
    def runs(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
        return list(zip(edges[::2], edges[1::2]))
    for a, b in runs(~active):
        if a and b < len(active) and (b-a)*.032 <= .128:
            active[a:b] = True
    for a, b in runs(active):
        if (b-a)*.032 < .256:
            active[a:b] = False
    n = math.ceil(duration*25)
    indices = np.floor((np.arange(n)+.5)/25/.032).astype(int)
    mask = np.zeros(n, bool)
    valid = indices < len(active)
    mask[valid] = active[indices[valid]]
    return mask, probabilities


def cached_tracks(sync_source, video_sha):
    """Only corrected/native caches with matching video and crop hashes are usable."""
    folder = Path(sync_source).resolve()
    report = load(folder/'metrics.json')
    if report['protocol']['version'] not in NATIVE_VERSIONS:
        raise ValueError('SyncNet cache has an uncorrected timeline; run native preprocessing')
    if report['provenance']['video_sha256'] != video_sha:
        raise ValueError('SyncNet cache belongs to a different video')
    tracks = []
    for track in report['tracks']:
        index = track['track']
        crop = folder/f'crop-{index:05d}.avi'
        if not crop.exists():
            crop = folder/f'upstream/pycrop/sample/{index:05d}.avi'
        if sha256(crop) != track['crop_sha256']:
            raise ValueError('cached face crop changed')
        tracks.append({**track, 'crop': str(crop),
                       'distances_file': str(folder/f'distances-{index:05d}.npy')})
    return report, tracks


def _measure(sample_path, output, *, repo=None, sync_source=None, rules=None,
        mouth_python=DEFAULT_MOUTH_PYTHON, face_model=DEFAULT_FACE_MODEL,
        vad_model=DEFAULT_VAD_MODEL, device='cuda:0', mouth_cache=None):
    import numpy as np
    sample, video = source(sample_path)
    rules = copy.deepcopy(validate_rules(rules or DEFAULT_RULES))
    info = probe(video)
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'run_status.json', {'status': 'processing'})
    try:
        if not info['audio_present']:
            np.save(out/'speech.npy', np.zeros(math.ceil(info['duration']*25), bool))
            np.save(out/'mouth.npy', np.full(math.ceil(info['duration']*25), np.nan))
            write_json(out/'features.json', {'duration': info['duration'], 'tracks': [],
                'speech_sha256': sha256(out/'speech.npy'), 'mouth_sha256': sha256(out/'mouth.npy'),
                'face_model_sha256': None, 'vad_model_sha256': None, 'syncnet_model_sha256': None,
                'known_failure': 'missing_output_audio'})
            write_json(out/'source_sample.json', sample)
            return finish(out, rules)
        if sync_source is None:
            if repo is None:
                raise ValueError('SyncNet repo or native cache required')
            sync_source = out/'syncnet'
            run_sync(sample_path, repo, sync_source, device=device)
        sync, tracks = cached_tracks(sync_source, sample['provenance']['video_sha256'])
        audio = out/'audio.wav'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-copyts', '-start_at_zero', '-i', str(video), '-vn', '-ac', '1',
                        '-af', 'aresample=async=1:first_pts=0', '-ar', '16000', '-c:a', 'pcm_s16le', str(audio)], check=True)
        speech, probabilities = speech_frames(audio, vad_model, info['duration'])
        write_json(out/'vad.json', {'hop_seconds': .032, 'probabilities': probabilities,
                                  'model_sha256': sha256(vad_model)})
        np.save(out/'speech.npy', speech, allow_pickle=False)
        mouth = out/'mouth.npy'
        job = {'id': sample['id'], 'video_sha256': sample['provenance']['video_sha256'],
               'duration': info['duration'], 'tracks': tracks, 'output': str(mouth)}
        if mouth_cache:
            cache = load(Path(mouth_cache).with_suffix('.json'))
            if cache['video_sha256'] != job['video_sha256'] or cache['model_sha256'] != sha256(face_model):
                raise ValueError('mouth cache source/model mismatch')
            if cache['data_sha256'] != sha256(mouth_cache):
                raise ValueError('mouth cache changed')
            np.save(mouth, np.load(mouth_cache, allow_pickle=False), allow_pickle=False)
        else:
            write_json(out/'mouth_jobs.json', [job])
            with (out/'mouth.log').open('w') as log:
                subprocess.run([str(mouth_python), str(PACKAGE/'lip'/'mouth.py'),
                                '--jobs', str(out/'mouth_jobs.json'), '--model', str(face_model)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        for track in tracks:
            track['distances_sha256'] = sha256(track['distances_file'])
        observations = {'duration': info['duration'], 'tracks': tracks,
                        'speech_sha256': sha256(out/'speech.npy'), 'mouth_sha256': sha256(mouth),
                        'face_model_sha256': sha256(face_model), 'vad_model_sha256': sha256(vad_model),
                        'syncnet_model_sha256': sync['protocol']['model_sha256'],
                        'syncnet_source': str(Path(sync_source).resolve())}
        write_json(out/'features.json', observations)
        write_json(out/'source_sample.json', sample)
        return finish(out, rules)
    except Exception as exc:
        write_json(out/'run_status.json', {'status': 'failed', 'error': str(exc)})
        raise


def finish(out, rules):
    import numpy as np
    out = Path(out)
    features = load(out/'features.json')
    sample, _ = source(out/'source_sample.json')
    for key in ('speech', 'mouth'):
        if sha256(out/f'{key}.npy') != features[f'{key}_sha256']:
            raise ValueError('lip sync feature file changed')
    tracks = []
    for track in features['tracks']:
        if sha256(track['distances_file']) != track['distances_sha256']:
            raise ValueError('SyncNet distances changed')
        tracks.append({**track, 'distances': np.load(track['distances_file'], allow_pickle=False)})
    rows = observe_windows(np.load(out/'speech.npy'), np.load(out/'mouth.npy'), tracks,
                           features['duration'], rules)
    protocol = {'version': VERSION, 'video_sha256': sample['provenance']['video_sha256'],
                'rules': rules, 'observations_sha256': digest(rows), 'duration': features['duration'],
                'features_sha256': sha256(out/'features.json'),
                'syncnet_model_sha256': features['syncnet_model_sha256'],
                'face_model_sha256': features['face_model_sha256'], 'vad_model_sha256': features['vad_model_sha256']}
    if features.get('known_failure'):
        protocol['known_failure'] = features['known_failure']
    sample.setdefault('observations', {})['lip_sync'] = rows
    sample['provenance']['lip_sync_protocol'] = protocol
    metric = score_sample(sample)
    write_json(out/'sample.json', sample)
    write_json(out/'metrics.json', {'sample_id': sample['id'], 'metrics': {METRIC: metric}, 'protocol': protocol})
    write_json(out/'run_status.json', {'status': 'complete'})
    from presentation_bench.lip.report import render
    render(sample, out)
    return sample


def revalidate(source_path, output, rules, *, sample=None):
    import shutil
    source_path, out = Path(source_path).resolve(), Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name in ('features.json', 'source_sample.json', 'speech.npy', 'mouth.npy'):
        shutil.copyfile(source_path/name, out/name)
    if sample is not None:
        previous = load(out/'source_sample.json')
        if previous['provenance']['video_sha256'] != sample['provenance']['video_sha256']:
            raise ValueError('lip sync cache belongs to another video')
        write_json(out/'source_sample.json', sample)
    return finish(out, validate_rules(rules))


def run(sample_path, output, *, repo=None, sync_source=None, rules=None,
        mouth_python=DEFAULT_MOUTH_PYTHON, face_model=DEFAULT_FACE_MODEL,
        vad_model=DEFAULT_VAD_MODEL, device='cuda:0', mouth_cache=None,
        cache_dir=CACHE/'lip_sync_features'):
    """Reuse measured features across batches; scoring always uses current rules."""
    settings = dict(repo=repo, sync_source=sync_source, rules=rules,
                    mouth_python=mouth_python, face_model=face_model,
                    vad_model=vad_model, device=device, mouth_cache=mouth_cache)
    if cache_dir is None or repo is None or sync_source is not None or mouth_cache is not None:
        return _measure(sample_path, output, **settings)
    import fcntl
    from presentation_bench.lip.cache import identity, store_features
    sample, _ = source(sample_path)
    signature = identity(sample['provenance']['video_sha256'], repo, face_model, vad_model, device)
    key = digest(signature)
    cache = Path(cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    entry = cache/key
    started = time.monotonic()
    with (cache/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (entry/'entry.json').exists():
            if load(entry/'entry.json')['identity'] != signature:
                raise ValueError('lip sync cache identity changed')
            print('Lip sync: reusing measured audio/video features', flush=True)
            result = revalidate(entry, output, rules or DEFAULT_RULES, sample=sample)
            hit = True
        else:
            result = _measure(sample_path, output, **settings)
            store_features(output, entry, signature)
            hit = False
        write_json(Path(output)/'performance.json', {'cache_hit':hit, 'cache_entry':str(entry),
                   'seconds':time.monotonic()-started})
        return result
