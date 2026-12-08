import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from presentation_bench.common.data import write_json


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run(command, timeout=600):
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f'media tool failed: {command[0]}: {exc}') from exc
    if completed.returncode:
        raise ValueError(f'{command[0]} failed: {completed.stderr[-1500:]}')
    return completed.stdout


def probe(path):
    data = json.loads(run([os.environ.get('BENCH_FFPROBE', 'ffprobe'), '-v', 'error',
                           '-show_streams', '-show_format', '-of', 'json', str(path)]))
    videos = [s for s in data['streams'] if s['codec_type'] == 'video']
    if not videos:
        raise ValueError('no video stream')
    video = videos[0]
    audio = next((s for s in data['streams'] if s['codec_type'] == 'audio'), None)
    duration = float(video.get('duration', data.get('format', {}).get('duration', 0)))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('invalid video duration')
    rotation = next((s['rotation'] for s in video.get('side_data_list',[]) if 'rotation' in s),
                    video.get('tags',{}).get('rotate',0))
    rotation = float(rotation) % 360
    if not math.isfinite(rotation) or min(abs(rotation-a) for a in (0,90,180,270,360)) > .01:
        raise ValueError('unsupported video rotation; expected 0/90/180/270 degrees')
    rotation = round(rotation/90)*90 % 360
    width,height = int(video['width']),int(video['height'])
    display_width,display_height = (height,width) if rotation in (90,270) else (width,height)
    return {'duration': duration, 'width': display_width, 'height': display_height,
            'encoded_width':width, 'encoded_height':height, 'rotation_degrees':rotation,
            'orientation':'ffmpeg_autorotate_display',
            'fps': video.get('avg_frame_rate'), 'audio_present': audio is not None,
            'audio_duration': float(audio['duration']) if audio and 'duration' in audio else None}


def extract(video, output, interval=2., max_frames=120, decode_check=False, frame_width=960,
            include_last_frame=False):
    if not math.isfinite(interval) or interval <= 0 or max_frames < 1:
        raise ValueError('interval and max_frames must be positive')
    if type(frame_width) is not int or frame_width < 64 or frame_width % 2:
        raise ValueError('frame_width must be an even integer >=64')
    video, out = Path(video).resolve(), Path(output).resolve()
    info = probe(video)
    out.mkdir(parents=True, exist_ok=False)
    ffmpeg = os.environ.get('BENCH_FFMPEG', 'ffmpeg')
    prefix = [ffmpeg, '-v', 'error', '-nostdin', '-threads', '1']
    if decode_check:
        run(prefix + ['-i', str(video), '-f', 'null', '-'])
    audio_path = None
    if info['audio_present']:
        audio_path = 'audio.wav'
        run(prefix + ['-i', str(video), '-vn', '-ac', '1', '-ar', '16000', str(out/audio_path)])
    # ffmpeg select retains source timestamps. showinfo reports the actual selected
    # PTS; -vsync 0 prevents output frame duplication and timestamp fabrication.
    actual_interval = max(interval, info['duration'] / max_frames)
    command = [ffmpeg, '-v', 'info', '-nostdin', '-threads', '1', '-i', str(video),
               '-vf', f'select=isnan(prev_selected_t)+gte(t-prev_selected_t\\,{max(0., actual_interval-1e-6)}),showinfo,scale={frame_width}:-2',
               '-vsync', '0', '-frames:v', str(max_frames), '-threads', '1', str(out/'frame-%05d.jpg')]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if completed.returncode:
        raise ValueError(f'frame extraction failed: {completed.stderr[-1500:]}')
    import re
    times = [float(t) for t in re.findall(r'\bn:\s*\d+.*?\bpts_time:([\d.eE+-]+)', completed.stderr)]
    paths = sorted(out.glob('frame-*.jpg'))
    if not paths or len(times) < len(paths):
        raise ValueError('frame timestamps missing')
    frames = [{'id': f'frame_{i:05d}', 'time': t, 'path': p.name}
              for i, (p, t) in enumerate(zip(paths, times))]
    for frame, path in zip(frames, paths):
        frame['sha256'] = sha256(path)
    tail = None
    if include_last_frame:
        # Decode the last second with original PTS. update=1 retains the last
        # actual frame, rather than inventing a screenshot at metadata duration.
        tail_path = out/'frame-tail.jpg'
        completed = subprocess.run([ffmpeg, '-v', 'info', '-nostdin', '-threads', '1',
            '-copyts', '-sseof', str(-min(1., info['duration'])), '-i', str(video),
            '-vf', f'showinfo,scale={frame_width}:-2', '-an', '-vsync', '0', '-update', '1',
            '-threads', '1', str(tail_path)], capture_output=True, text=True, timeout=600)
        tail_times = [float(t) for t in re.findall(r'\bn:\s*\d+.*?\bpts_time:([\d.eE+-]+)', completed.stderr)]
        if completed.returncode or len(tail_times) < 2:
            raise ValueError('last-frame decoded PTS unavailable')
        tail = {'pts':tail_times[-1], 'frame_duration':tail_times[-1]-tail_times[-2]}
        if tail['pts'] > frames[-1]['time']+1e-6:
            frames.append({'id':'frame_tail', 'time':tail['pts'], 'path':tail_path.name,
                           'sha256':sha256(tail_path)})
    evidence = {'schema_version': '1.0', 'video': str(video), 'video_sha256': sha256(video),
                'media': info, 'frames': frames, 'audio': audio_path,
                'audio_sha256': sha256(out/audio_path) if audio_path else None,
                'sampling': {'requested_interval': interval, 'effective_interval': actual_interval,
                             'max_frames': max_frames, 'frame_width':frame_width, 'timestamp_method': 'decoded_frame_pts'},
                'decoded_tail':tail,
                'decode_check': 'passed' if decode_check else 'not_run',
                'transcript': [], 'ocr': []}
    write_json(out/'evidence.json', evidence)
    return evidence


def windows(evidence, seconds=3., max_gap=.2):
    from presentation_bench.common.data import number, unique
    number(seconds, 'window seconds', .25, 10)
    frames = evidence['frames']
    unique(frames, 'frames')
    times = [number(f['time'], 'frame time', 0) for f in frames]
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('ordered unique actual-PTS frames required')
    duration = evidence.get('media', {}).get('duration') or evidence.get('probe', {}).get('duration') or evidence.get('duration')
    if duration is None:
        duration = evidence.get('metadata', {}).get('duration')
    if duration is None:
        duration = probe(evidence['video'])['duration']
    number(duration, 'duration', .001)
    if times[-1] > duration+1e-6:
        raise ValueError('frame time outside media duration')
    if times[0] > max_gap or duration-times[-1] > max_gap or any(b-a > max_gap+1e-6 for a, b in zip(times, times[1:])):
        raise ValueError('quality assessment requires full-video dense sampling with gaps <=0.2s')
    transcript = evidence.get('transcript', [])
    unique(transcript, 'transcript')
    for row in transcript:
        number(row['start'], 'ASR start', 0)
        number(row['end'], 'ASR end', row['start'], duration+.1)
        if not isinstance(row.get('text'), str):
            raise ValueError('ASR text required')
    groups = []
    for index in range(math.ceil(duration/seconds)):
        start, end = index*seconds, min((index+1)*seconds, duration)
        selected = [f for f in frames if start <= f['time'] < end]
        if not selected:
            raise ValueError('empty frozen window')
        groups.append({'id': f'w{index:04d}', 'start': start, 'end': end, 'frames': selected,
                       'transcript': [r for r in transcript if r['start'] < end and r['end'] > start]})
    return groups

