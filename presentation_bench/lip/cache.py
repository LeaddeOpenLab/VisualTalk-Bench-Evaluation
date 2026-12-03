"""Persistent measured features, independent of the sample name and score thresholds."""

import hashlib
import inspect
from pathlib import Path
import shutil
from presentation_bench.common.data import load
from presentation_bench.common.media import sha256
from presentation_bench.common.data import write_json


def identity(video_sha256, repo, face_model, vad_model, device):
    from presentation_bench.lip.evaluate import speech_frames
    repo = Path(repo)
    files = {name:sha256(repo/name) for name in (
        'data/syncnet_v2.model', 'detectors/s3fd/weights/sfd_face.pth',
        'run_pipeline.py', 'SyncNetInstance.py', 'SyncNetModel.py')}
    files.update(face_model=sha256(face_model), vad_model=sha256(vad_model),
                 mouth_code=sha256(Path(__file__).with_name('mouth.py')),
                 vad_code=hashlib.sha256(inspect.getsource(speech_frames).encode()).hexdigest())
    return {'version':'lip_sync_features_v1', 'video_sha256':video_sha256, 'files':files,
            'device':device, 'native_timeline':True, 'face_scale':.5, 'min_face_size':40,
            'fps':25, 'audio_hz':16000, 'vshift':15}


def store_features(source, target, signature):
    source, target = Path(source), Path(target)
    features = load(source/'features.json')
    sample = load(source/'source_sample.json')
    if sample['provenance']['video_sha256'] != signature['video_sha256']:
        raise ValueError('lip sync cache video mismatch')
    target.mkdir(parents=True, exist_ok=True)
    for name in ('speech', 'mouth'):
        path = source/(name+'.npy')
        if sha256(path) != features[name+'_sha256']:
            raise ValueError('lip sync feature changed: '+name)
        shutil.copyfile(path, target/path.name)
    for i, track in enumerate(features['tracks']):
        for field, checksum, filename in (
                ('crop', 'crop_sha256', f'crop-{i:05d}.avi'),
                ('distances_file', 'distances_sha256', f'distances-{i:05d}.npy')):
            original = Path(track[field])
            if sha256(original) != track[checksum]:
                raise ValueError('lip sync track changed: '+field)
            shutil.copyfile(original, target/filename)
            track[field] = str((target/filename).resolve())
    shutil.copyfile(source/'source_sample.json', target/'source_sample.json')
    write_json(target/'features.json', features)
    write_json(target/'entry.json', {'identity':signature})
