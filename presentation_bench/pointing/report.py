import base64
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path


LABELS = {'hit':'命中','miss':'未命中','unknown':'无法判断','not_applicable':'无可评分指向',
          'multiple_speech_segments':'分语音段查看','multiple_actions':'分段查看'}


"""One offline entry for automatic speech-segment pointing evaluation."""


def _escape(value):
    return html.escape(str(value), quote=True)


def _label(status):
    return {'pass':'通过','fail':'不通过','near':'轻微偏离','not_pointing':'未指示（计入指示动作率分母）'}.get(status, LABELS.get(status, status))


def _target_overlay(run_dir, segments):
    targets = {row['frame_id']: row for row in json.loads((run_dir/'targets.json').read_text())}
    manifest = json.loads((run_dir/'manifest.json').read_text())
    times = {row['id']: row['time'] for row in manifest['frames']}
    return [dict(start=s['start'], end=s['end'], frames=[
        dict(time=times[fid], box=targets[fid].get('bar_bbox_pixels')
             if targets[fid].get('status') == 'located' else None,
             size=targets[fid].get('source_size'),
             label=targets[fid].get('metric_quote', '目标'))
        for fid in s['frames']]) for s in segments if s.get('frames')]


def _image(path, digest=None):
    path = Path(path)
    raw = path.read_bytes()
    if digest and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('report evidence changed: '+str(path))
    mime = 'image/png' if path.suffix.lower() == '.png' else 'image/jpeg'
    return f'data:{mime};base64,'+base64.b64encode(raw).decode('ascii')


def _figures(segment, run_dir):
    images = []
    judgment = segment.get('B', {})
    if judgment.get('run_dir') and judgment.get('evidence'):
        directory = Path(judgment['run_dir'])
        if not directory.is_absolute():
            directory = run_dir/directory
        inputs = json.loads((directory/'input_manifest.json').read_text())
        views = {r['frame_id']: r for r in inputs['frames']}
        for row in judgment['evidence'][:5]:
            view = views[row['frame_id']]
            uri = _image(view['highlighted_path'], view['highlighted_sha256'])
            caption = f"指向证据 · {row['time']:.2f} 秒 · 模型观察："+row.get('observation', '')
            images.append(f'<figure><img loading="lazy" src="{uri}" alt="B线仅高亮目标的模型输入"><figcaption>{_escape(caption)}</figcaption></figure>')
    return ''.join(images)


def _segment_row(segment, run_dir):
    b = segment['B']
    b_status = b['status']
    identity = segment.get('identity') or {}
    target = ' '.join(str(identity.get(k, '')) for k in ('series', 'metric', 'value', 'unit')).strip()
    if segment.get('matched_body_texts'):
        target = ' / '.join(segment['matched_body_texts'])
    target = target or '目标未确定'
    start, end = float(segment['start']), float(segment['end'])
    button = f'<button class="play-segment" data-start="{start}" data-end="{end}">播放 {start:.2f}–{end:.2f} 秒</button>'
    reasons = ''
    if b.get('reason'):
        reasons += f'<p>B 模型原文：{_escape(b["reason"])}</p>'
    for match in b.get('target_matching', []):
        labels = {'title_only':'仅匹配标题','body_not_found':'正文未找到','role_uncertain':'正文角色或定位待确认','ambiguous':'目标对应有歧义'}
        reasons += f'<p>正文匹配 · {_escape(labels.get(match["match_status"], match["match_status"]))}：{_escape(match["reason"])}</p>'
    citations=''.join(f'<li><button class="seek-evidence" data-time="{e["time"]}">查看 {e["time"]:.2f} 秒</button> {_escape(e.get("observation",""))}</li>' for e in b.get('evidence',[]))
    if citations:reasons+='<p>B 引用的实际证据帧：</p><ul>'+citations+'</ul>'
    if b.get('chunks') and len(b['chunks']) > 1:
        chunks = '；'.join(f"{c['window'][0]:.2f}–{c['window'][1]:.2f} 秒：{_label(c['status'])}" for c in b['chunks'])
        reasons += f'<p>B 长段分批结果：{_escape(chunks)}</p>'
    detail = f'<details><summary>判定依据</summary>{reasons}{_figures(segment, run_dir)}</details>'
    return (f'<tr><td>{_escape(segment["id"])}</td><td>{button}</td><td>{_escape(target)}'
            f'<div class="muted transcript">{_escape(segment.get("text", ""))}</div></td>'
            f'<td><span class="status {b_status}">{_escape(_label(b_status))}</span></td></tr>'
            f'<tr class="details-row"><td colspan="4">{detail}</td></tr>')


def publish_report(run_dir, destination=None):
    """Publish only a completed run; the HTML embeds video and evidence."""
    run_dir = Path(run_dir).resolve()
    state = json.loads((run_dir/'run_status.json').read_text())
    raw_result = (run_dir/'result.json').read_bytes()
    if state.get('status') != 'complete' or hashlib.sha256(raw_result).hexdigest() != state.get('result_sha256'):
        raise ValueError('only a completed, unchanged evaluation can publish the current report')
    result = json.loads(raw_result)
    video_path = Path(result['video'])
    raw_video = video_path.read_bytes()
    if hashlib.sha256(raw_video).hexdigest() != result['video_sha256']:
        raise ValueError('report source video changed')
    video_url = 'data:video/mp4;base64,'+base64.b64encode(raw_video).decode('ascii')
    segments = result['speech_segments']
    overlay_json = json.dumps(_target_overlay(run_dir, segments), ensure_ascii=False).replace('<', '\\u003c')
    b_counts = Counter(s.get('B', {}).get('status', 'unknown') for s in segments)
    def counts_text(counts):
        return ' · '.join(f'{_label(k)} {counts[k]} 段' for k in ('hit', 'near', 'miss', 'not_pointing', 'unknown', 'not_applicable') if counts[k]) or '暂无可评分语音段'
    priority=''.join(f'<button class="play-segment" data-start="{s["start"]}" data-end="{s["end"]}">{_escape((s.get("identity") or {}).get("metric", "目标未确定"))} · {_label(s["B"]["status"])}</button> ' for s in segments if s.get('frames') and s['B']['status']=='unknown')
    priority = '<p>未确定片段：'+priority+'</p>' if priority else ''
    rows = ''.join(_segment_row(s, run_dir) for s in segments)
    excluded = result.get('excluded_speech', [])
    omitted = ''
    if excluded:
        items = ''.join(f'<li>{float(s["start"]):.2f}–{float(s["end"]):.2f} 秒 · {_escape(s.get("text", ""))} · {_escape(s.get("reason", ""))}</li>' for s in excluded)
        omitted = f'<details><summary>未纳入指向评分的语音（{len(excluded)} 段）</summary><ul>{items}</ul></details>'
    sampling = result.get('sampling', {})
    sampling_hz = result.get('sampling_hz') or (sampling.get('hz') if isinstance(sampling, dict) else None)
    sampling_text = f'按 {sampling_hz:g} fps 全片固定抽取原始真实帧' if sampling_hz else str(sampling)
    question = video_path.parent.name.replace('question-', 'Q').replace('Q0', 'Q')
    published = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    scene = result.get('scene_detection')
    scene_note = ''
    quality_note = ''
    if result.get('primary_branch') == 'B':
        from presentation_bench.worker import pointing_metrics
        metrics = pointing_metrics(result, {'model': 'report'})
        score, rate = metrics['pointing_accuracy_b'], metrics['pointing_rate']
        quality_note = '<p><strong>指向准确性（Pointing Accuracy）：准确指到 100、轻微偏离 50、明显未指到 0。</strong>无法判断单列。'
        if score['value'] is not None:
            quality_note += f'可判断部分得分 {score["value"]:.2f}/100；覆盖率 {score["details"]["coverage"]:.1%}。'
        quality_note += '</p>'
        if result.get('unindicated_policy') or b_counts['not_pointing']:
            quality_note += '<p>目标由语音和页面独立确定后才判断手势。未指示不进入指向准确率，进入指示动作率分母；未知及不适用排除。</p>'
        if rate['value'] is not None:
            d=rate['details']
            quality_note += f'<p><strong>指示动作率（Pointing Rate，副指标）：{rate["value"]:.2f}%</strong>；有指示 {d["indicating_segments"]}/{d["eligible_segments"]} 段。命中、轻微偏离和未命中均计入有指示片段；该指标记录指示动作频率。</p>'
        else:
            quality_note += '<p>指示动作率：无符合条件且手部动作可判断的目标段。</p>'
    catalog = result.get('catalog_uncertainty', {})
    catalog_note = (f'<p>目标身份有 {catalog["unconfirmed_candidate_observations"]} 条候选观测未确认，'
        f'涉及 {catalog["reference_frames_with_unconfirmed"]} 个参考帧：同一编号的身份冲突，或缺少可见指标及依据。'
        '这些候选未用于目标定位，原始观测和原因完整保留；相关语音段仍进入评分，证据不足时为未知。</p>'
        if catalog.get('unconfirmed_candidate_observations') else '')
    if scene:
        cuts = '、'.join(f'{c["time"]:.2f} 秒' for c in scene['cuts']) or '未发现切页'
        scene_note = (f'<p>换页检测：PySceneDetect · {scene["scene_count"]} 页；切页点：{cuts}。'
                      f'检测耗时 {scene["elapsed_seconds"]:.2f} 秒，无逐帧大模型页面核验。</p>')
    document = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{_escape(question)} · {float(result['duration']):.2f} 秒全视频评测</title>
<style>body{{margin:0;background:#f3f5f7;color:#1c2836;font:16px/1.65 system-ui,sans-serif}}main{{max-width:1180px;margin:24px auto;padding:26px;background:white;border-radius:12px}}h1{{margin:0;font-size:27px}}.muted{{color:#647080}}.summary{{background:#eef4fa;padding:14px 18px;border-radius:8px}}video{{display:block;width:100%;max-height:620px;background:#101c26;border-radius:8px}}button{{border:0;border-radius:6px;padding:8px 12px;background:#1a5bad;color:white;font:inherit;cursor:pointer}}#play-full{{margin:12px 0}}table{{width:100%;border-collapse:collapse;margin-top:20px}}th,td{{text-align:left;vertical-align:top;padding:10px;border-bottom:1px solid #e2e7ee}}th{{background:#f5f7f9}}.transcript{{font-size:14px;margin-top:3px}}.status{{white-space:nowrap;font-weight:650}}.hit{{color:#12764d}}.miss{{color:#b43737}}.unknown,.not_applicable{{color:#647080}}.mismatch{{background:#fff6e7}}details{{padding:8px 0}}summary{{cursor:pointer;color:#24558e}}.details-row td{{padding:0 12px}}figure{{margin:14px 0}}figure img{{width:100%;max-width:1000px}}figcaption{{font-size:14px;color:#586477}}.table-wrap{{overflow-x:auto}}@media(max-width:800px){{main{{margin:5px;padding:12px}}th,td{{padding:7px}}button{{font-size:14px}}}}</style></head>
<body><main><h1>{_escape(question)} · {float(result['duration']):.2f} 秒全视频自动评测</h1>
<p class="muted">完整视频 {float(result['duration']):.2f} 秒；语音自动分段并匹配页面内容，{_escape(sampling_text)}。评测覆盖全片的自动分段。</p>
{scene_note}
{catalog_note}
{quality_note}
<div class="summary"><div>指向准确性（Pointing Accuracy）· 目标与手势判断：{_escape(counts_text(b_counts))}</div><div>共 {len(segments)} 个语音段。</div></div>
<p>B 整体判断该语音段是否出现明确指向目标的动作。证据不足保留未知，可展开判定依据查看实际高亮帧。</p>

{priority}
<button id="play-full" type="button">播放完整视频</button><span id="playing" class="muted"></span>
<div style="position:relative"><video id="video" controls preload="metadata" playsinline src="{video_url}"></video><svg id="target-overlay" aria-label="评测目标黄色框" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none" preserveAspectRatio="xMidYMid meet"><rect id="target-box" hidden fill="none" stroke="#ffcc00" stroke-width="3" vector-effect="non-scaling-stroke"/></svg></div>
<p id="target-caption" class="muted">黄色框显示本次评测实际使用的目标区域。</p>
<div class="table-wrap"><table><thead><tr><th>语音段</th><th>时间 / 视频</th><th>目标与语音</th><th>B 评分</th></tr></thead><tbody>{rows}</tbody></table></div>
{omitted}<p class="muted">视频及评测帧已内嵌，可独立下载后离线查看。指向判断依据为视频采样帧；其结论按语音段给出。生成于 {published}。</p></main>
<script type="application/json" id="target-data">{overlay_json}</script>
<script>
(()=>{{
const player=document.getElementById('video'),svg=document.getElementById('target-overlay'),box=document.getElementById('target-box'),caption=document.getElementById('target-caption');
const segments=JSON.parse(document.getElementById('target-data').textContent);
function drawTarget(time){{
 const segment=segments.find(s=>s.start<=time&&time<s.end);
 const frame=segment?.frames.reduce((a,b)=>Math.abs(b.time-time)<Math.abs(a.time-time)?b:a);
 box.style.display='none';
 if(!frame?.box||!frame.size){{caption.textContent=segment?'当前采样位置未定位目标框':'当前不在指向评分语音段内';return;}}
 const [x1,y1,x2,y2]=frame.box;
 svg.setAttribute('viewBox',`0 0 ${{frame.size[0]}} ${{frame.size[1]}}`);
 for(const [key,value] of Object.entries({{x:x1,y:y1,width:x2-x1,height:y2-y1}}))box.setAttribute(key,value);
 box.removeAttribute('hidden');box.style.display='';caption.textContent='黄色框：'+frame.label+'（评测实际使用的目标区域）';
}}
for(const event of ['loadedmetadata','seeking','seeked','timeupdate'])player.addEventListener(event,()=>drawTarget(player.currentTime));
if(player.requestVideoFrameCallback){{const update=(_,meta)=>{{drawTarget(meta.mediaTime);player.requestVideoFrameCallback(update);}};player.requestVideoFrameCallback(update);}}
drawTarget(player.currentTime);
}})();
</script>
<script>const video=document.getElementById('video'),playing=document.getElementById('playing');let stopAt=null;function playRange(start,end){{stopAt=end;video.currentTime=start;video.play().catch(e=>{{if(e.name!=='AbortError')playing.textContent='播放失败，请使用播放器控件重试';}});playing.textContent=end===null?' 完整视频':' '+start.toFixed(2)+'–'+end.toFixed(2)+' 秒';video.scrollIntoView({{behavior:'smooth',block:'center'}})}}document.querySelectorAll('.play-segment').forEach(button=>button.addEventListener('click',()=>playRange(Number(button.dataset.start),Number(button.dataset.end))));document.querySelectorAll('.seek-evidence').forEach(button=>button.addEventListener('click',()=>{{stopAt=null;video.pause();video.currentTime=Number(button.dataset.time);playing.textContent=' 证据帧 '+Number(button.dataset.time).toFixed(2)+' 秒';video.scrollIntoView({{behavior:'smooth',block:'center'}});}}));document.getElementById('play-full').addEventListener('click',()=>playRange(0,null));video.addEventListener('timeupdate',()=>{{if(stopAt!==null&&video.currentTime>=stopAt){{video.pause();stopAt=null;}}}});</script></body></html>'''
    from presentation_bench.common.data import write_json
    from presentation_bench.common.media import sha256
    destination = Path(destination) if destination else run_dir/'report.html'
    destination.write_text(document, encoding='utf-8')
    write_json(run_dir/'report_location.json', {'report':str(destination.resolve()),
        'report_sha256':sha256(destination)})
    return destination
