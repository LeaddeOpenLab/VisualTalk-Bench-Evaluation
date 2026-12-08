"""Extract upper-body poses and save reproducible Jerk measurements."""
import html
from pathlib import Path
from presentation_bench.common.data import bound_sample, write_json
from presentation_bench.motion.pose import extract_pose
from presentation_bench.motion.scoring import score_sample


def run(sample_path, output, model_path, fps=15., min_visibility=.5):
    sample = bound_sample(sample_path)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'run_status.json', {'status':'processing'})
    try:
        labels = extract_pose(sample, model_path, fps, min_visibility)
        sample['observations']['motion'] = labels['observations']['motion']
        metric = score_sample(sample)
        metric['details'].update(video_sha256=labels['video_sha256'],
                                 min_visibility=min_visibility,
                                 limitations=sample['observations']['motion']['limitations'])
        motion=sample['observations']['motion']
        metric['details'].update({k:motion[k] for k in ('model_sha256','mediapipe_version',
            'image_width','image_height','rotation_degrees','orientation','extraction_protocol')})
        write_json(out/'labels.json', labels)
        write_json(out/'sample.json', sample)
        write_json(out/'metric.json', metric)
        write_json(out/'metrics.json', {'metrics':{'jerk':metric}})
        d = metric['details']
        def show(value):
            return 'unavailable' if value is None else f'{value:.6f}'
        page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Jerk smoothness</title>'
                '<h1>Jerk smoothness (lower is smoother)</h1><p>'+html.escape(sample['id'])+'</p>'
                '<p>Full-video Jerk: '+show(metric['value'])+' '+html.escape(metric['unit'])+'</p>'
                '<p>Observed-window Jerk: '+show(d['observed_value'])+'</p>'
                f"<p>Valid windows: {d['valid_windows']}/{d['total_windows']} ({d['window_coverage']:.1%})</p>"
                f"<p>Valid frames: {d['valid_frames']}/{d['total_frames']}</p>"
                '<p>'+html.escape(d['limitation'])+'</p>'
                '<p><a href="sample.json">Pose observations</a> · <a href="metric.json">Measurement and protocol</a></p></html>')
        (out/'report.html').write_text(page)
        write_json(out/'run_status.json', {'status':'complete'})
        return metric
    except Exception as exc:
        write_json(out/'run_status.json', {'status':'failed', 'error':str(exc)})
        raise
