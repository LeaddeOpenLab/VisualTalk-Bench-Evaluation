"""Video-backed inspection of each synchronisation decision."""

import html
from pathlib import Path
import subprocess
from presentation_bench.lip.scoring import score_sample


LABELS = {'pass': '通过', 'fail': '未通过', 'unassessable': '不可测', 'no_speech': '静音，不计分',
          'weak_audio_mouth_match': '音嘴对应弱', 'poor_original_alignment': '原始时间位置匹配差',
          'timing_offset': '时间偏移超限', 'mouth_motion_frozen': '说话时嘴部运动不足',
          'insufficient_visible_speech': '可观察的说话证据不足'}


def render(sample, output):
    out = Path(output)
    metric = score_sample(sample)
    detail = metric['details']
    video = out/'video.mp4'
    if not video.exists():
        source = Path(sample['output']['video']).resolve()
        if source.suffix.lower() in ('.mp4', '.webm'):
            video.symlink_to(source)
        else:
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(source), '-c:v', 'libx264',
                            '-crf', '18', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-movflags', '+faststart', str(video)], check=True)
    if not (out/'poster.jpg').exists():
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '0', '-i', str(video),
                        '-frames:v', '1', '-vf', 'scale=960:-2', str(out/'poster.jpg')], check=True)
    table = []
    for row in sample['observations']['lip_sync']:
        offset = '—' if row['offset_ms'] is None else f"{row['offset_ms']:+.0f}"
        zero = '—' if row['zero_offset_distance'] is None else f"{row['zero_offset_distance']:.2f}"
        reason = '；'.join(LABELS[k] for k in row['reasons']) or '—'
        table.append(f'''<tr><td><button onclick="seek({row['start']})">{row['start']:.2f}–{row['end']:.2f} s</button></td>
<td>{LABELS[row['status']]}</td><td>{row['speech_seconds']:.2f}</td><td>{row['observed_speech_seconds']:.2f}</td><td>{offset}</td><td>{zero}</td><td>{reason}</td></tr>''')
    rules = sample['provenance']['lip_sync_protocol']['rules']
    text = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>口型同步达标率</title>
<style>body{{font:16px/1.6 system-ui;max-width:1200px;margin:30px auto;padding:0 18px;background:#f6f8fc;color:#202a39}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:8px;border:1px solid #dbe1eb}}button{{padding:7px;cursor:pointer}}video{{width:100%;max-height:650px}}.notice{{padding:12px;background:#fff0c9}}</style>
<h1>口型同步达标率：{metric['value']:.2f} / 100</h1><p>{html.escape(sample['id'])}</p>
<p class="notice">分数为通过时长占全部说话时长的比例；通过、未通过和不可测时长分别统计。</p>
<p>说话 {detail['speech_seconds']:.2f} 秒；通过 {detail['passed_seconds']:.2f} 秒；未通过 {detail['failed_seconds']:.2f} 秒；不可测 {detail['unassessable_seconds']:.2f} 秒。覆盖率 {detail['duration_coverage']:.1%}；分数范围 {detail['score_bounds'][0]:.2f}–{detail['score_bounds'][1]:.2f}。</p>
<p>嘴部运动检查覆盖率 {detail['mouth_motion_coverage']:.1%}：说话时嘴部静止的比例参与片段判定；关键点缺失时保留已有的音嘴匹配测量。</p>
<video id="v" controls src="video.mp4" poster="poster.jpg" preload="metadata"></video>
<p><button onclick="step(-1)">上一帧（40 ms）</button> <button onclick="step(1)">下一帧（40 ms）</button> <span id="time"></span></p>
<table><tr><th>定位片段</th><th>判定</th><th>说话秒数</th><th>可观察秒数</th><th>偏移 ms</th><th>原位距离</th><th>原因</th></tr>{''.join(table)}</table>
<p>正偏移表示嘴部晚于声音。本次评测参数：|偏移| ≤ {rules['max_abs_offset_ms']:g} ms，Sync-C ≥ {rules['min_sync_c']:g}，原位距离 ≤ {rules['max_zero_offset_distance']:g}；嘴部运动不足的说话时间占比 ≤ {rules['max_frozen_speech_fraction']:.0%}。</p>
<p><a href="sample.json">逐段证据</a> · <a href="metrics.json">分数与评分参数</a></p>
<script>const v=document.getElementById('v');function seek(t){{v.pause();v.currentTime=t;v.scrollIntoView({{block:'center'}})}}function step(n){{v.pause();v.currentTime=Math.max(0,Math.min(v.duration,v.currentTime+n/25))}}v.ontimeupdate=()=>document.getElementById('time').textContent=v.currentTime.toFixed(3)+' s';</script></html>'''
    (out/'index.html').write_text(text, encoding='utf-8')
