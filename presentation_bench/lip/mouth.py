"""MediaPipe subprocess worker (can run in the existing pose environment)."""

import argparse
import json
import math
from pathlib import Path


def measure(job, model_path):
    import cv2
    import mediapipe as mp
    import numpy as np
    n = math.ceil(job['duration'] * 25)
    values = np.full(n, np.nan)
    owners = np.zeros(n, dtype=int)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    for track in job['tracks']:
        capture = cv2.VideoCapture(track['crop'])
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                target = track['first_frame'] + index
                if target >= n:
                    break
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = detector.detect_for_video(image, index * 40)
                owners[target] += 1
                if result.face_landmarks:
                    landmarks = np.asarray([[p.x, p.y] for p in result.face_landmarks[0]])
                    scale = np.linalg.norm(landmarks[33]-landmarks[263])
                    if scale > 0:
                        values[target] = np.mean([np.linalg.norm(landmarks[a]-landmarks[b])
                                                  for a, b in [(82, 87), (13, 14), (312, 317)]]) / scale
                index += 1
        capture.release()
    values[owners != 1] = np.nan
    output = Path(job['output'])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, values, allow_pickle=False)
    print(json.dumps({'id': job.get('id'), 'frames': n,
                      'mouth_visible': int(np.isfinite(values).sum())}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    args = parser.parse_args()
    for job in json.loads(args.jobs.read_text()):
        measure(job, args.model)


if __name__ == '__main__':
    main()
