"""Export generation inputs and share their video layout with submission scanning."""
from pathlib import Path, PurePosixPath

from .dataset import write_jsonl


def video_path(case_id, scene_id):
    """Preserve frozen IDs, including the slash between source and question."""
    for value in (case_id, scene_id):
        parts = value.split('/')
        if not value or any(p in ('', '.', '..') for p in parts) or '\\' in value:
            raise ValueError('task ID cannot be used as a video path: '+value)
    if '/' in scene_id:
        raise ValueError('scene_id must be a single path component')
    return PurePosixPath(case_id, scene_id+'.mp4').as_posix()


def export_tasks(suite, output):
    output = Path(output).expanduser().resolve()
    targets = [output/'tasks.jsonl', output/'tasks.md']
    if any(p.exists() for p in targets):
        raise ValueError('task export already exists; use a new output directory')

    def asset(asset_id):
        value = suite['assets'][asset_id]
        return {'asset_id': asset_id, 'path': str((suite['root']/value['path']).resolve()),
                'sha256': value['sha256']}

    rows = []
    lines = ['# Generation tasks', '',
             'Save each MP4 at its output_video path relative to your videos directory.',
             'Asset paths are absolute on this machine. Evaluation answers are excluded.', '']
    for case in suite['cases']:
        row = {k: case[k] for k in ('case_id', 'source_id', 'question_id', 'domain',
                                    'language', 'prompt', 'scene_count', 'constraints')}
        row.update(reference_assets=[asset(a) for a in case['reference_assets']],
                   avatar_asset=asset(case['avatar_asset']),
                   scenes=[{**s, 'output_video': video_path(case['case_id'], s['scene_id'])}
                           for s in case['scenes']])
        rows.append(row)
        lines.extend(['## '+case['case_id'], '', case['prompt'], '',
                      'Language: '+case['language']+'; scenes: '+str(case['scene_count']), '',
                      'Avatar: `'+row['avatar_asset']['path']+'`', ''])
        lines.extend('Reference: `'+a['path']+'`' for a in row['reference_assets'])
        lines.extend(['', 'Scene outputs (in order):', ''])
        lines.extend('- `'+s['output_video']+'`' for s in row['scenes'])
        lines.append('')
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(targets[0], rows)
    targets[1].write_text('\n'.join(lines), encoding='utf-8')
    return {'status': 'passed', 'suite': suite['manifest']['suite'], 'requests': len(rows),
            'scenes': sum(len(r['scenes']) for r in rows),
            'tasks': str(targets[0]), 'readable_tasks': str(targets[1]),
            'dataset_fingerprint': suite['fingerprint']}
