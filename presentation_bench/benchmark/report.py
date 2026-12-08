"""Request/domain views over the existing source-balanced aggregation."""
from collections import Counter
import html
import json
from pathlib import Path
from presentation_bench.common.data import load
from presentation_bench.execution import save
from presentation_bench.reporting import summarize
from .dataset import write_jsonl
from .protocol import DIMENSIONS, DOMAINS


def metric_status(name,metric,stages):
    from presentation_bench.worker import STAGES
    stage=next(s for s,names in STAGES.items() if name in names)
    state=stages.get(stage,{}).get('status')
    if state in ('failed','missing_input'):return state
    d=metric.get('details',{})
    if metric.get('value') is not None:return 'scored'
    if d.get('applicable') is False or (name=='speech_visual_alignment' and d.get('not_applicable',0)>0 and not metric.get('n')):
        return 'not_applicable'
    c=d.get('counts',{})
    if c.get('not_applicable',0)>0 and not any(c.get(k,0) for k in ('hit','near','miss','unknown','not_pointing')):
        return 'not_applicable'
    if d.get('unknown',0) or c.get('unknown',0) or d.get('observed_value') is not None:return 'unknown'
    return 'skipped'


def write_reports(out,suite,validation,cfg,mode):
    out=Path(out);engine=load(out/'evaluation/results.json');reports=engine['reports']
    keys={(c['source_id'],c['question_id']):c for c in suite['cases']}
    scenes=[]
    for report in reports:
        case=keys[report['source_id'],report['question_id']]
        scenes.append({**report,'case_id':case['case_id'],'domain':case['domain'],
            'task_language':case['language'],'mode':mode,
            'metric_statuses':{n:metric_status(n,m,report['stages']) for n,m in report['metrics'].items()}})
    write_jsonl(out/'scores.jsonl',scenes)
    def subset(selected,cases):
        pairs={(c['source_id'],c['question_id']) for c in cases}
        sub={**cfg,'sources':[{'id':d['id'],'questions':[q for q in d['questions'] if (d['id'],q['id']) in pairs]}
                              for d in cfg['sources'] if any((d['id'],q['id']) in pairs for q in d['questions'])],
             'videos':[v for v in cfg['videos'] if (v['source_id'],v['question_id']) in pairs]}
        return summarize(selected,sub)[0] if selected else {}
    requests=[]
    for model in sorted({r['model_id'] for r in scenes}):
        for case in suite['cases']:
            group=[r for r in scenes if r['model_id']==model and r['case_id']==case['case_id']]
            if not group:continue
            evaluated=sum(mode=='real' and all(s['status']=='complete' for s in r['stages'].values()) and r['generation_status']=='complete' for r in group)
            requests.append({'model_id':model,'case_id':case['case_id'],'domain':case['domain'],
                'expected_scenes':len(group),'submitted_scenes':sum(r['generation_status']=='complete' for r in group),
                'evaluated_scenes':evaluated,'complete':evaluated==len(group),
                'metrics':subset(group,[case]).get(model,{}),
                'metric_status_counts':dict(Counter(s for r in group for s in r['metric_statuses'].values()))})
    coverage={}
    for model in sorted({r['model_id'] for r in scenes}):
        group=[r for r in scenes if r['model_id']==model];req=[r for r in requests if r['model_id']==model]
        coverage[model]={'expected_requests':len(req),'submitted_requests':sum(r['submitted_scenes']==r['expected_scenes'] for r in req),
            'evaluated_requests':sum(r['complete'] for r in req),'expected_scenes':len(group),
            'submitted_scenes':sum(r['generation_status']=='complete' for r in group),
            'evaluated_scenes':sum(r['evaluated_scenes'] for r in req),
            'stage_status_counts':dict(Counter(s['status'] for r in group for s in r['stages'].values())),
            'metric_status_counts':dict(Counter(s for r in group for s in r['metric_statuses'].values()))}
    summary={'suite':suite['manifest']['suite'],'dataset_version':suite['manifest']['dataset_version'],
        'dataset_fingerprint':suite['fingerprint'],'mode':mode,'status':engine['status'],
        'dimensions':DIMENSIONS,'models':engine['summary'],'coverage':coverage,'requests':requests,
        'domains':{d:subset([r for r in scenes if r['domain']==d],[c for c in suite['cases'] if c['domain']==d]) for d in DOMAINS},
        'aggregation':suite['protocol']['aggregation'],'missing':validation['missing'],'invalid':validation['invalid'],
        'aggregation_errors':engine['aggregation_errors']}
    save(out/'summary.json',summary)
    esc=lambda v:html.escape(str(v),quote=True)
    sections=['<!doctype html><html lang="en"><meta charset="utf-8"><title>VisualTalk-Bench</title>',
        '<style>body{font:16px system-ui;margin:2rem;max-width:1300px}td,th{border:1px solid #ccc;padding:8px}table{border-collapse:collapse}pre{white-space:pre-wrap}</style>',
        '<h1>VisualTalk-Bench</h1><p>Mode: '+esc(mode)+'; status: '+esc(engine['status'])+'</p>',
        '<p>Five dimensions; speech/visual factuality are separate. Pointing rate is supplementary. No overall blended score.</p>',
        '<p><a href="evaluation/index.html">Existing detailed HTML and evidence</a> · <a href="scores.jsonl">Scene results</a> · <a href="summary.json">All summaries</a> · <a href="run_config.json">Actual configuration</a></p>',
        '<h2>Request and scene coverage</h2><pre>'+esc(json.dumps(coverage,ensure_ascii=False,indent=2))+'</pre>']
    if mode=='mock':sections.append('<p><strong>OFFLINE PIPELINE TEST ONLY. No ASR, judge or pose model scoring was performed; values are unavailable.</strong></p>')
    for domain,models in [('all',summary['models']),*summary['domains'].items()]:
        sections.append('<h2>'+esc(domain)+'</h2><table><tr><th>Model</th><th>Metric</th><th>Full value</th><th>Observed mean</th><th>Unit</th><th>Complete / expected</th></tr>')
        for model,metrics in models.items():
            for name,m in metrics.items():
                sections.append('<tr>'+''.join('<td>'+esc('—' if v is None else v)+'</td>' for v in
                    (model,name,m['value'],m['observed_macro_mean'],m['unit'],f"{m['complete_cases']}/{m['expected_cases']}"))+'</tr>')
        sections.append('</table>')
    sections.append('<h2>Requests</h2>')
    for r in requests:sections.append('<details><summary>'+esc(r['model_id']+' / '+r['case_id'])+'</summary><pre>'+esc(json.dumps(r,ensure_ascii=False,indent=2))+'</pre></details>')
    sections.append('<h2>Missing / invalid submissions</h2><pre>'+esc(json.dumps({'missing':validation['missing'],'invalid':validation['invalid']},ensure_ascii=False,indent=2))+'</pre></html>')
    (out/'index.html').write_text(''.join(sections),encoding='utf-8')
    return summary
