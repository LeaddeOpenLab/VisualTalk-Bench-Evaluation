"""Per-video evidence and source-balanced summaries, without a blended score."""

import csv
import html
import os
from pathlib import Path
from statistics import mean
from urllib.parse import quote
from presentation_bench.common.aggregate import aggregate
from presentation_bench.execution import save
from presentation_bench.worker import STAGES


LABELS = {'speech_visual_alignment':'语音画面一致性',
          'visual_fact_accuracy':'画面事实正确率', 'speech_fact_accuracy':'语音事实正确率',
          'pointing_accuracy_b':'指向准确率', 'pointing_rate':'指示动作率',
          'avatar_visual_quality':'整帧视觉质量', 'jerk':'动作平滑度 Jerk ↓'}


def summarize(reports, cfg):
    names = [k for stage in cfg['stages'] for k in STAGES[stage]]
    repeats = {}
    scenes = {}
    for row in cfg['videos']:
        scene = row.get('scene_id', '')
        model = row['model_id']
        scenes.setdefault((model, row['source_id'], row['question_id']), set()).add(scene)
        key = (model, row['source_id'], row['question_id'], scene)
        repeats[key] = max(repeats.get(key, 1), row['repeat_id'])
    incompatible, errors = set(), []
    for name in names:
        values = [dict(sample_id=r['id'], metrics={name:r['metrics'][name]}) for r in reports]
        try:
            aggregate(values)
            if name.startswith('pointing_accuracy_') or name=='pointing_rate':
                signatures = {(m['details'].get('protocol_version'), m['details'].get('judge'),
                               m['details'].get('sampling_hz')) for r in reports
                              if (m:=r['metrics'][name])['n']}
                if len(signatures) > 1: raise ValueError('different pointing protocols/judges')
        except ValueError as exc:
            incompatible.add(name); errors.append(name+': '+str(exc))
    output = {}
    for model in sorted({r['model_id'] for r in reports}):
        expected = {(d['id'], q['id'], s, r) for d in cfg['sources'] for q in d['questions']
                    for s in scenes.get((model, d['id'], q['id']), {''})
                    for r in range(1, repeats.get((model, d['id'], q['id'], s), 1)+1)}
        if cfg.get('cohort_scope') == 'selected_videos':
            expected = {(r['source_id'], r['question_id'], r.get('scene_id', ''), r['repeat_id'])
                        for r in cfg['videos'] if r['model_id'] == model}
        selected = [r for r in reports if r['model_id'] == model]
        output[model] = {}
        for name in names:
            documents, scored, partial = {}, 0, 0
            unit = next((r['metrics'][name]['unit'] for r in selected if r['metrics'][name]['status'] == 'ok'),
                        selected[0]['metrics'][name]['unit'])
            for row in selected:
                metric = row['metrics'][name]
                if metric['status'] != 'ok': continue
                scored += 1
                if metric['details'].get('completion_rate', 1) < 1:
                    partial += 1
                documents.setdefault(row['source_id'], {}).setdefault(row['question_id'], {}).setdefault(
                    row.get('scene_id', ''), []).append(metric['value'])
            pdf_scores = {pdf: mean(mean(mean(v) for v in scene_values.values()) for scene_values in questions.values())
                          for pdf, questions in documents.items()}
            observed = mean(pdf_scores.values()) if pdf_scores and name not in incompatible else None
            known_only = name in ('pointing_accuracy_b','pointing_rate') and any(
                r['metrics'][name]['details'].get('score_scope')=='known_segments' for r in selected)
            output[model][name] = {'value': observed if known_only or scored-partial == len(expected) else None,
                'role':'supplementary' if name=='pointing_rate' else selected[0]['metrics'][name]['details'].get('role','primary'),
                'observed_macro_mean': observed, 'unit': unit,
                'scored_cases': scored, 'expected_cases': len(expected),
                'complete_cases': scored-partial, 'partial_cases': partial,
                'submitted_cases': len(selected), 'sources': pdf_scores,
                'aggregation': 'repeat -> scene -> question -> source equally' if any(r.get('scene_id') for r in cfg['videos']) else 'repeat -> question -> source equally',
                'cohort_scope': cfg.get('cohort_scope', 'full_documents'),
                'score_scope':'known_segments' if known_only else 'full_cohort',
                'reason': 'incompatible scoring protocols' if name in incompatible else
                          'statistic over eligible known segments; unknowns reported separately' if known_only else
                          'incomplete observations; observed mean is partial' if partial else
                          'incomplete cohort; observed mean is partial' if scored < len(expected) else None}
            if name=='pointing_accuracy_b' and any(r['metrics'][name]['details'].get('primary_branch')=='B' for r in selected):
                total=sum(r['metrics'][name]['n'] for r in selected)
                unknown=sum(r['metrics'][name]['details'].get('counts',{}).get('unknown',0) for r in selected)
                missing=len(expected)-sum(r['metrics'][name]['n']>0 for r in selected)
                causes={}
                for row in selected:
                    for cause,count in row['metrics'][name]['details'].get('unknown_reason_counts',{}).items():
                        causes[cause]=causes.get(cause,0)+count
                output[model][name]['pointing_coverage']={
                    'policy':'report_only_no_gate', 'known_segments':total-unknown,
                    'unknown_rate':unknown/total if total else None,'unknown_segments':unknown,'total_segments':total,
                    'not_pointing_segments':sum(r['metrics'][name]['details'].get('counts',{}).get('not_pointing',0) for r in selected),
                    'unscored_cases':len(expected)-scored,'missing_cases':missing,'unknown_reason_counts':causes}
    return output, errors


def display(value, unit):
    if value is None: return '—'
    return f'{value*100:.2f}%' if unit == 'ratio' else f'{value:.2f}'


def write_reports(out, data):
    out = Path(out)
    save(out/'results.json', data)
    save(out/'summary.json', data['summary'])
    with (out/'scores.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model_id','source_id','question_id','repeat_id','metric','value','unit','status','coverage','reason',
                         'unknown_rate','known_segments','unknown_segments','not_pointing_segments','scene_id','observed_value','valid_windows','total_windows',
                         'language','mediapipe_version','pose_model_sha256'])
        for row in data['reports']:
            for name,m in row['metrics'].items():
                d = m['details']; coverage = d.get('duration_coverage', d.get('coverage', d.get('window_coverage')))
                writer.writerow([row['model_id'],row['source_id'],row['question_id'],row['repeat_id'],name,
                                 m['value'],m['unit'],m['status'],coverage,m.get('reason'),
                                 d.get('unknown_rate'),d.get('known_segments'),d.get('counts',{}).get('unknown'),
                                 d.get('counts',{}).get('not_pointing'),row.get('scene_id',''),d.get('observed_value'),d.get('valid_windows'),d.get('total_windows'),
                                 row.get('language'),d.get('mediapipe_version'),d.get('model_sha256')])
    with (out/'model_scores.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model_id','metric','value','observed_macro_mean','unit','scored_cases','expected_cases','complete_cases','partial_cases',
                         'unknown_rate','known_segments','unknown_segments','not_pointing_segments','score_scope'])
        for model, metrics in data['summary'].items():
            for name,m in metrics.items():
                gate=m.get('pointing_coverage',{})
                writer.writerow([model,name,m['value'],m['observed_macro_mean'],m['unit'],m['scored_cases'],m['expected_cases'],m['complete_cases'],m['partial_cases'],
                                 gate.get('unknown_rate'),gate.get('known_segments'),gate.get('unknown_segments'),
                                 gate.get('not_pointing_segments'),m.get('score_scope')])
    esc = lambda value: html.escape(str(value), quote=True)
    def url(path):
        return quote(os.path.relpath(Path(path), out), safe='/')
    def link(path, label):
        return f'<a href="{url(path)}">{esc(label)}</a>' if path and Path(path).exists() else ''
    summary_rows = []
    for model, metrics in data['summary'].items():
        for name,m in metrics.items():
            gate=m.get('pointing_coverage');gate_text='—'
            if gate:
                rate=gate['unknown_rate']
                gate_text=f'已判断 {gate["known_segments"]}；未知 {gate["unknown_segments"]}；未指向 {gate["not_pointing_segments"]}；未知率 '+(f'{rate:.1%}' if rate is not None else '无数据')+''
            summary_rows.append(f'<tr><td>{esc(model)}</td><td>{esc(LABELS[name])}</td>'
                f'<td>{display(m["value"],m["unit"])}</td><td>{display(m["observed_macro_mean"],m["unit"])}</td>'
                f'<td>{m["scored_cases"]}/{m["expected_cases"]}</td><td>{m["complete_cases"]}/{m["expected_cases"]}</td><td>{esc(gate_text)}</td></tr>')
    cards = []
    for row in data['reports']:
        scores = []
        for name,m in row['metrics'].items():
            stage = next(s for s,keys in STAGES.items() if name in keys and s in row['stages'])
            d = m['details']; coverage = d.get('duration_coverage', d.get('coverage', d.get('window_coverage')))
            bounds = d.get('score_bounds', d.get('bounds'))
            diagnostic = ('覆盖率 '+f'{coverage:.1%}' if isinstance(coverage,(int,float)) else '')
            if name == 'jerk':
                diagnostic += '；局部观察值 '+display(d.get('observed_value'),m['unit'])+' '+m['unit']+'；越低越平滑'
            if name in ('visual_fact_accuracy', 'speech_fact_accuracy'):
                diagnostic += '；基准：独立题目标准答案'
                if 'category_counts' in d:
                    counts = d['category_counts']
                    diagnostic += (f'；正确 {d["correct"]}/{d["judged"]}；明确错误 {d["incorrect"]}'
                                   f'；答案支持 {counts["supported"]}；合理补充或举例 {counts["valid_extension"]}'
                                   f'；无法确定 {counts["uncertain"]}；执行失败 {d["failed"]}')
            if isinstance(bounds, list): diagnostic += '；范围 '+ '–'.join(display(v,m['unit']) for v in bounds)
            if name == 'pointing_rate' and 'eligible_segments' in d:
                diagnostic += (f'；有指示 {d["indicating_segments"]}/{d["eligible_segments"]}；未指示 {d["not_pointing_segments"]}'
                               f'；排除未知 {d["excluded_unknown"]}、不适用 {d["excluded_not_applicable"]}；指标含义：指示动作频率')
            if d.get('primary_branch') == 'B':
                diagnostic += '；已知指向准确率；未知率单列'
                diagnostic += '；'+' / '.join(f'{label} {d["counts"][state]}' for state,label in
                    [('hit','准确'),('near','轻微偏离'),('miss','明显未指到'),('unknown','无法判断')])
                diagnostic += f'；无明确指向 {d["counts"].get("not_pointing", 0)}；不适用 {d["counts"].get("not_applicable", 0)}'
                if d.get('unknown_rate') is not None:
                    diagnostic+=f'；未知率 {d["unknown_rate"]:.1%}；已判断 {d.get("known_segments",0)} 段'
            if m.get('reason'): diagnostic += '；'+m['reason']
            evidence = link(row['stages'][stage].get('report'), '查看证据')
            scores.append(f'<tr><td>{esc(LABELS[name])}</td><td>{display(m["value"],m["unit"])}</td>'
                          f'<td>{esc(diagnostic.strip("；"))}</td><td>{evidence}</td></tr>')
        video = row.get('video')
        player = (f'<video controls preload="none" src="{url(video)}"></video>'
                  if video and Path(video).exists() else '<p>无已完成的视频，已记录生成状态。</p>')
        scene_title = ' / '+row['scene_id'] if row.get('scene_id') else ''
        title = f'{row["model_id"]} / {row["source_id"]} / {row["question_id"]}{scene_title} / 第{row["repeat_id"]}次'
        if row.get('language'):title += ' / '+row['language']
        log_links = [link(out/'videos'/row['id']/stage/'state.json', stage+' 状态/日志位置') for stage in row['stages']]
        cards.append(f'<section><h2>{esc(title)}</h2>{player}<table><tr><th>指标</th><th>分数</th><th>覆盖和原因</th><th>证据</th></tr>'
                     +''.join(scores)+'</table><p>'+' · '.join(x for x in log_links if x)+'</p></section>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>批量视频评测</title>
<style>body{font:16px/1.6 system-ui;max-width:1250px;margin:30px auto;padding:0 20px;background:#f5f7fa;color:#243247}
table{border-collapse:collapse;width:100%;background:white}td,th{border:1px solid #dce2ea;padding:9px;text-align:left}
section{background:white;padding:20px;margin:24px 0;border-radius:10px}video{width:100%;max-height:600px}a{color:#2463af}.notice{padding:16px;background:#fff2d6}</style>
<h1>批量视频评测</h1>'''
    page += f'<p>状态：{esc(data["status"])}</p><p><a href="scores.csv">逐视频 CSV</a> · <a href="model_scores.csv">模型汇总 CSV</a> · <a href="results.json">完整结果</a></p>'
    selected_only = any(m.get('cohort_scope') == 'selected_videos' for values in data['summary'].values() for m in values.values())
    cohort = '本次评测使用配置中列出的视频。' if selected_only else '完整均分要求同一批源样本、问题及重复次数都有可评分结果。'
    page += '<p class="notice">每项指标分别计分。'+cohort+'已评分部分均分与样本覆盖率分别展示。未知、未生成及执行失败按状态记录。</p>'
    page += '<p>指向准确率按已判断片段计算，同时展示未知率；各指标分别记录观察完成情况。</p>'
    page += '<table><tr><th>模型</th><th>指标</th><th>指标均分（指向为已知部分）</th><th>已评分部分均分</th><th>已评分/应评</th><th>完整观察/应评</th><th>指向判断数量与未知率</th></tr>'+''.join(summary_rows)+'</table>'
    page += ''.join(f'<p>{esc(e)}</p>' for e in data['aggregation_errors'])+''.join(cards)+'</html>'
    (out/'index.html').write_text(page, encoding='utf-8')
