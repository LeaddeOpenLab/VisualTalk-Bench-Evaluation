"""Portable report showing every reviewed frame, including defect evidence."""

import base64
import html
from pathlib import Path
from presentation_bench.visual.evaluate import CATEGORIES, METRIC, REGIONS, SEVERITIES, clip_score


def write_report(output, report):
    output = Path(output)
    metric, protocol = report['metrics'][METRIC], report['protocol']
    details = metric['details']
    esc = lambda value: html.escape(str(value), quote=True)
    by_id = {f['id']: f for f in report['frames']}
    score = '不可评估' if metric['value'] is None else f"{metric['value']:.2f} / 100"
    body = [f"<h1>整帧视觉质量</h1><div class='summary'><strong>{score}</strong>"
            f"<span>可评分时长覆盖率 {details['duration_coverage']:.1%}</span>"
            f"<span>已评分 {details['assessed_windows']} / {details['planned_windows']} 段</span></div>",
            f"<p>{esc(report['video'])}</p><p>模型：{esc(protocol['model'])}；版本：{esc(protocol['version'])}；"
            f"每 {protocol['window_seconds']:g} 秒一段；目标抽帧率 {protocol['sampling_hz']:g} 帧/秒。</p>",
            "<p>总分为可评分片段按时长加权的均值。评测依据为下方展示的采样帧；"
            "各部位的可评估状态及覆盖率分别记录。</p>",
            "<p>规则：无缺陷 100；一类轻微 75；多类轻微 50；一类严重 25；多类严重 0。"
            "每类只计一次，严重优先；手和身体共用一个计分类别。</p>",
            '<h2>部位覆盖情况</h2><table><tr><th>部位</th><th>至少部分可检查的片段时长占比</th></tr>']
    body += [f"<tr><td>{label}</td><td>{details['region_coverage'][key]:.1%}</td></tr>" for key, label in REGIONS.items()]
    body.append('</table>')
    body.append('<p>整帧无参考画质：人物、图表文字与背景独立检查；明显重复或半透明人物按严重渲染缺陷计分，相应片段最多 25 分。</p>')
    if details['duration_coverage'] < 1:
        low, high = details['score_bounds']
        body.append(f"<p>计入未评分片段的时长后，分数下界与上界为 {low:.2f}–{high:.2f}。</p>")
    body.append('<h2>类别明细</h2><table><tr><th>类别</th><th>轻微片段</th><th>严重片段</th><th>可检查时长占比</th></tr>')
    for key, label in CATEGORIES.items():
        counts = details['category_counts'][key]
        body.append(f"<tr><td>{label}</td><td>{counts['minor']}</td><td>{counts['major']}</td>"
                    f"<td>{details['category_coverage'][key]:.1%}</td></tr>")
    body.append('</table><p>点击画面放大；左右方向键检查相邻抽样帧，Esc 关闭。</p>')
    for window in report['windows']:
        obs = window['observation']
        value = clip_score(obs) if obs is not None else None
        label = '不可评估' if value is None else f'{value} 分'
        body.append(f"<section><h2>{window['start']:.2f}–{window['end']:.2f} 秒 · {label}</h2>")
        flagged = {}
        if obs is None:
            body.append(f"<p class='warning'>本段未评分：{esc(window['error'])}</p>")
        else:
            if 'scope_checks' in obs:
                body.append('<h3>整帧检查记录</h3>')
                for scope, check in obs['scope_checks'].items():
                    body.append(f"<p>{esc(scope)} · {esc(check['status'])}：{esc(check['reason'])}</p>")
                check = obs['presenter_duplication']
                body.append(f"<p>重复人物 · {esc(check['status'])}：{esc(check['reason'])}</p>")
            body.append('<table><tr><th>检查项</th><th>结果</th><th>原因 / 对应画面</th></tr>')
            for key, check in obs['checks'].items():
                evidence = esc(check['reason'])
                for item in check['evidence']:
                    links = []
                    for fid in item['frame_ids']:
                        links.append(f"<a href='#{esc(fid)}'>{by_id[fid]['time']:.2f}s · {esc(fid)}</a>")
                        flagged.setdefault(fid, []).append(CATEGORIES[key]+' / '+item['description'])
                    region = REGIONS.get(item['region'], '全画面')
                    evidence += (f"<p><b>{region} · {SEVERITIES[item['severity']]}</b>：{esc(item['description'])}<br>"
                                 + '，'.join(links)+'</p>')
                body.append(f"<tr class='{check['severity']}'><td>{CATEGORIES[key]}</td>"
                            f"<td>{SEVERITIES[check['severity']]}</td><td>{evidence}</td></tr>")
            body.append('</table>')
            for entry in obs['unassessable_regions']:
                body.append(f"<p>未评估：{REGIONS[entry['region']]} — {esc(entry['reason'])}</p>")
        body.append('<div class="gallery">')
        for fid in window['frame_ids']:
            frame = by_id[fid]
            encoded = base64.b64encode((output/frame['path']).read_bytes()).decode('ascii')
            caption = f"{frame['time']:.3f}s · {fid}"
            note = '；'.join(flagged.get(fid, []))
            body.append(f"<figure id='{esc(fid)}' class='{'flagged' if note else ''}'>"
                        f"<img loading='lazy' src='data:image/png;base64,{encoded}' alt='{esc(caption)}' "
                        f"data-caption='{esc(caption + (' — '+note if note else ''))}'>"
                        f"<figcaption>{esc(caption)}{' · 有缺陷证据' if note else ''}</figcaption></figure>")
        body.append('</div></section>')
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>整帧视觉质量</title><style>body{font:16px/1.65 system-ui,sans-serif;margin:28px auto;max-width:1200px;padding:0 20px;color:#203040;background:#f7f9fc}
.summary{display:flex;gap:26px;align-items:center;flex-wrap:wrap}.summary strong{font-size:34px;color:#174b81}table{width:100%;border-collapse:collapse;background:white}
td,th{padding:10px;text-align:left;border:1px solid #d7e0e9;vertical-align:top}td p{margin:5px 0}section{margin-top:28px;padding:18px;background:white;border:1px solid #d7e0e9;border-radius:12px}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px;margin-top:15px}figure{margin:0;border:2px solid #d7e0e9;padding:5px;scroll-margin-top:20px}
figure.flagged{border-color:#c54a44}figure:target{outline:4px solid #dd9517}.gallery img{width:100%;cursor:zoom-in;display:block}figcaption{font-size:13px}
.comparison{display:flex;gap:16px}.comparison>div{flex:1;min-width:0}.comparison p{text-align:center}.major,.warning{background:#ffeded}.minor{background:#fff6e4}.unassessable{color:#6c7180}a{color:#1467ac}body>p{overflow-wrap:anywhere}
dialog{width:95vw;max-width:1500px;border:0;border-radius:8px;padding:12px}dialog::backdrop{background:#000b}dialog img{display:block;max-width:100%;max-height:80vh;margin:auto}
button{font-size:16px;padding:7px 14px;cursor:pointer}.controls{display:flex;gap:12px;justify-content:center;margin-bottom:10px}#caption{text-align:center}</style>'''
    document += ''.join(body)+'''<dialog id="viewer"><div class="controls"><button id="prev">上一帧</button><button id="next">下一帧</button><button id="close">关闭</button></div><div class="comparison"><div><img id="large" alt="实际抽样画面"><p id="caption"></p></div></div></dialog>
<script>const pictures=[...document.querySelectorAll('.gallery img')],viewer=document.getElementById('viewer');let current=0;
function show(i){current=Math.max(0,Math.min(pictures.length-1,i));document.getElementById('large').src=pictures[current].src;document.getElementById('caption').textContent=pictures[current].dataset.caption;if(!viewer.open)viewer.showModal()}
pictures.forEach((p,i)=>p.addEventListener('click',()=>show(i)));document.getElementById('prev').onclick=()=>show(current-1);document.getElementById('next').onclick=()=>show(current+1);document.getElementById('close').onclick=()=>viewer.close();document.addEventListener('keydown',e=>{if(viewer.open&&e.key==='ArrowLeft')show(current-1);if(viewer.open&&e.key==='ArrowRight')show(current+1)});</script></html>'''
    (output/'report.html').write_text(document, encoding='utf-8')
