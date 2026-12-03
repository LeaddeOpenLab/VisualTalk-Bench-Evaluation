import math
import os
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile
import time
from presentation_bench.common.data import load, digest
from presentation_bench.common.media import sha256, probe
from presentation_bench.common.data import result
from presentation_bench.common.data import write_json


def source(sample_path):
    sample = load(sample_path)
    video = Path(sample['output']['video']).resolve()
    if sha256(video) != sample['provenance']['video_sha256']:
        raise ValueError('video changed since import')
    return sample, video


def summarize_sync(distances, shift=15):
    import numpy as np
    d = np.asarray(distances, dtype=float)
    if d.ndim != 2 or d.shape[1] != 2*shift+1 or not len(d) or not np.isfinite(d).all():
        raise ValueError('finite frame-by-offset distances required')
    average = d.mean(axis=0)
    index = int(average.argmin())
    return {'sync_c': float(np.median(average)-average[index]), 'sync_d': float(average[index]),
            'offset_frames': shift-index, 'offset_seconds': (shift-index)/25,
            'zero_offset_distance': float(average[shift]), 'evaluated_windows': len(d)}


def run_sync(sample_path, repo, output, face_scale=.5, min_face_size=40, device='cuda:0'):
    sample, video = source(sample_path)
    info = probe(video)
    if not info['audio_present']:
        raise ValueError('lip sync requires an audio stream')
    if not math.isfinite(face_scale) or not 0 < face_scale <= 2 or min_face_size < 1:
        raise ValueError('invalid face detection parameters')
    repo = Path(repo).resolve(); out = Path(output).resolve()
    checkpoint = repo/'data/syncnet_v2.model'
    detector = repo/'detectors/s3fd/weights/sfd_face.pth'
    for path in (checkpoint, detector, repo/'run_pipeline.py'):
        if not path.is_file():
            raise ValueError(f'missing SyncNet dependency: {path}')
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'run_status.json', {'status': 'processing'})
    scratch = tempfile.TemporaryDirectory(prefix='bench-syncnet-', dir=os.environ.get('BENCH_LOCAL_TMPDIR', '/tmp'))
    work = Path(scratch.name)
    started = time.monotonic()
    try:
        # Upstream preprocessing uses cwd-relative face detector weights.
        cmd = [sys.executable, str(repo/'run_pipeline.py'), '--videofile', str(video), '--reference', 'sample',
               '--data_dir', str(work/'upstream'), '--facedet_scale', str(face_scale), '--min_face_size', str(min_face_size)]
        cmd.append('--native_timeline')
        with (out/'pipeline.log').open('w') as log:
            env = os.environ.copy()
            env.setdefault('OMP_NUM_THREADS', '4')
            env.setdefault('MKL_NUM_THREADS', '4')
            subprocess.run(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
        preprocessed = time.monotonic()
        sys.path.insert(0, str(repo))
        import torch
        torch.set_num_threads(4)
        from SyncNetInstance import SyncNetInstance
        import numpy as np
        import pickle
        from types import SimpleNamespace
        # Only read pickles generated locally by the just-completed upstream pipeline.
        with (work/'upstream/pywork/sample/tracks.pckl').open('rb') as stream:
            tracks = pickle.load(stream)
        with (work/'upstream/pywork/sample/faces.pckl').open('rb') as stream:
            faces = pickle.load(stream)
        model = SyncNetInstance(device=device); model.loadParameters(str(checkpoint))
        options = SimpleNamespace(tmp_dir=str(work/'sync-tmp'), reference='sample', batch_size=20, vshift=15)
        rows = []
        covered = set()
        crops = sorted((work/'upstream/pycrop/sample').glob('0*.avi'))
        if len(crops) != len(tracks):
            raise ValueError('face track/crop mismatch')
        with torch.inference_mode():
            for i, (crop, track) in enumerate(zip(crops, tracks)):
                _, _, distances = model.evaluate(options, str(crop))
                np.save(out/f'distances-{i:05d}.npy', distances, allow_pickle=False)
                row = summarize_sync(distances)
                frame_ids = [int(f) for f in track['track']['frame']]
                covered.update(frame_ids)
                row.update(track=i, first_frame=min(frame_ids), last_frame=max(frame_ids), crop_sha256=sha256(crop))
                rows.append(row)
                shutil.copyfile(crop, out/f'crop-{i:05d}.avi')
        for name in ('tracks.pckl', 'faces.pckl'):
            shutil.copyfile(work/'upstream/pywork/sample'/name, out/name)
        write_json(out/'performance.json', {'preprocessing_seconds': preprocessed-started,
            'syncnet_and_persist_seconds': time.monotonic()-preprocessed,
            'temporary_storage': str(work.parent), 'persisted_frame_images': 0})
        # Report every track, not the best-confidence face. Concurrent tracks are ambiguous.
        seen = set(); ambiguous = False
        for track in tracks:
            ids = set(int(f) for f in track['track']['frame'])
            ambiguous |= bool(seen & ids); seen.update(ids)
        metrics = {}
        for name, direction in [('sync_c', 'higher'), ('sync_d', 'lower')]:
            total = sum(r['evaluated_windows'] for r in rows)
            value = sum(r[name]*r['evaluated_windows'] for r in rows)/total if total and not ambiguous else None
            metrics[name] = result(value, n=total, unit='embedding_distance' if name=='sync_d' else 'confidence_margin',
                direction=direction, reason=None if value is not None else 'no eligible face track or concurrent faces',
                details={'aggregation': 'window-weighted track scores; all offsets also reported'})
        commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        report = {'protocol': {'version': 'upstream-syncnet-native-timeline-v2', 'upstream_commit': commit,
                'model_sha256': sha256(checkpoint), 'detector_sha256': sha256(detector),
                'face_scale': face_scale, 'min_face_size': min_face_size, 'fps': 25, 'audio_hz': 16000,
                'vshift': 15, 'device': device,
                'source_files': {p: sha256(repo/p) for p in ['run_pipeline.py','SyncNetInstance.py','SyncNetModel.py']}},
                'provenance': {'sample_sha256': digest(sample), 'video_sha256': sha256(video)},
                'metrics': metrics, 'tracks': rows,
                'coverage': {'video_frames': len(faces), 'tracked_frames': len(covered),
                    'detected_frames': sum(bool(f) for f in faces), 'concurrent_tracks': ambiguous},
                'measurement': 'Native-timeline SyncNet distances and offsets for downstream VAD speech-window scoring.'}
        write_json(out/'metrics.json', report)
        write_json(out/'run_status.json', {'status': 'complete', 'report_sha256': digest(report)})
        return report
    except Exception as exc:
        write_json(out/'run_status.json', {'status': 'failed', 'error': str(exc)})
        raise
    finally:
        scratch.cleanup()

