"""Optional MediaPipe Tasks pose extraction for screen-space upper-body Jerk.

Estimated image coordinates are NOT ground truth 3-D motion or GENEA features.
"""
import math
import os
from pathlib import Path
import subprocess
import tempfile

from presentation_bench.common.media import probe, sha256


def extract_pose(sample, model_path, fps=15., min_visibility=.5):
    import numpy as np
    import mediapipe as mp
    from importlib.metadata import version
    if not Path(model_path).is_file():
        raise ValueError('provide a local MediaPipe pose_landmarker .task model')
    if not math.isfinite(fps) or not 0 < fps <= 60 or not 0 <= min_visibility <= 1:
        raise ValueError('invalid pose fps or visibility threshold')
    video = Path(sample['output']['video'])
    digest = sha256(video)
    if digest != sample['provenance']['video_sha256']:
        raise ValueError('video has changed since import')
    info = probe(video)
    width, height = info['width'], info['height']
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(Path(model_path).resolve())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=.5, min_pose_presence_confidence=.5,
        min_tracking_confidence=.5)
    joints = [11, 12, 13, 14, 15, 16]  # shoulders, elbows, wrists
    positions, validity = [], []
    frame_bytes = width * height * 3
    command = [os.environ.get('BENCH_FFMPEG', 'ffmpeg'), '-v', 'error', '-nostdin', '-threads', '1',
               '-i', str(video), '-vf', f'fps={fps}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '1', 'pipe:1']
    with tempfile.TemporaryFile() as errors, mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        try:
            while True:
                raw = process.stdout.read(frame_bytes)
                if not raw:
                    break
                if len(raw) != frame_bytes:
                    raise ValueError('truncated decoded pose frame')
                rgb = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                detected = detector.detect_for_video(image, round(len(positions)*1000/fps))
                landmarks = detected.pose_landmarks[0] if detected.pose_landmarks else None
                valid = bool(landmarks) and all(landmarks[j].visibility >= min_visibility for j in joints)
                # x and z use image-width units; correct y aspect ratio to avoid
                # mixing width-normalized and height-normalized coordinates.
                points = [[landmarks[j].x, landmarks[j].y*height/width, landmarks[j].z] for j in joints] if landmarks else [[0., 0., 0.] for _ in joints]
                positions.append(points)
                validity.append(valid)
            code = process.wait(timeout=30)
            if code:
                errors.seek(0)
                raise ValueError(errors.read().decode(errors='replace')[-1000:])
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
    if len(positions) < 4:
        raise ValueError('too few decoded pose frames')
    return {'sample_id': sample['id'], 'video_sha256': digest,
            'annotator': 'mediapipe_pose_landmarker', 'method': 'pose_estimator',
            'observations': {'motion': {'fps': fps, 'position_unit': 'image_width',
                'positions': positions, 'valid': validity, 'joints': joints,
                'model_sha256': sha256(model_path), 'min_visibility': min_visibility,
                'mediapipe_version':version('mediapipe'),
                'image_width':width, 'image_height':height,
                'rotation_degrees':info['rotation_degrees'],
                'orientation':info['orientation'], 'extraction_protocol':'display_oriented_pose_v2',
                'coordinate_system': 'image_width_normalized_xyz',
                'resampling': 'ffmpeg_fps_filter',
                'limitations': '2.5D pose estimate; detection jitter, edits and camera motion affect Jerk; not GENEA-comparable'}}}
