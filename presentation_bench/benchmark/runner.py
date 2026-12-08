"""Translate a submission to the legacy batch config and preserve its execution."""
import copy
import fcntl
import html
import json
import os
from pathlib import Path
import shlex
import sys
import time

from presentation_bench import batch
from presentation_bench.common.data import load, result
from presentation_bench.content.references import make_reference
from presentation_bench.execution import save
from .submission import validate, validate_rows, scan_videos
from .dataset import write_jsonl
from .report import write_reports


def load_env(path):
    path=Path(path)
    if not path.exists():return
    for i,line in enumerate(path.read_text().splitlines(),1):
        line=line.strip()
        if not line or line.startswith('#'):continue
        if line.startswith('export '):line=line[7:]
        key,sep,value=line.partition('=')
        if not sep or not key.strip().replace('_','a').isalnum():raise ValueError(f'invalid .env line {i}')
        parts=shlex.split(value,comments=True)
        if len(parts)>1:raise ValueError(f'quote .env value on line {i}')
        os.environ.setdefault(key.strip(),parts[0] if parts else '')


def load_settings_file(path):
    """Read user-authored configuration; worker-generated files stay JSON."""
    path = Path(path)
    if path.suffix.lower() in ('.yaml', '.yml'):
        import yaml  # Lazy import: `visualtalkbench --help` works without optional deps.
        return yaml.safe_load(path.read_text(encoding='utf-8'))
    return load(path)


def runtime_options(path=None):
    """CLI-only options from the same configuration file (not part of saved scoring settings)."""
    if not path:
        return {}
    raw = load_settings_file(path)
    if not isinstance(raw, dict):
        raise ValueError('config must be a mapping')
    options = raw.get('runtime', {})
    if not isinstance(options, dict) or set(options)-{'workers', 'timeout_seconds', 'stage_retries'}:
        raise ValueError('runtime supports workers, timeout_seconds and stage_retries')
    workers = options.get('workers', 1)
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError('runtime.workers must be 1..8')
    retries = options.get('stage_retries', 3)
    if type(retries) is not int or retries < 0:
        raise ValueError('runtime.stage_retries must be a non-negative integer')
    return options


def settings(path=None):
    """Build legacy evaluator settings from a public config file.

    API credentials are installed only in the current process environment,
    inherited by child workers. They are never returned, saved in run_config,
    or included in the results directory.
    """
    env = os.environ
    judge = {'name': env.get('BENCH_JUDGE_MODEL', 'Qwen/Qwen3-VL-8B-Instruct'),
             'base_url': env.get('BENCH_JUDGE_BASE_URL', 'http://127.0.0.1:8008/v1'),
             'api_key_env': 'BENCH_JUDGE_API_KEY'}
    models = Path(env.get('VISUALBENCH_MODELS', Path.cwd()/'models')).expanduser().resolve()
    value = {'judge': judge, 'avatar_judge': dict(judge),
             'content_judge': {'provider': env.get('BENCH_CONTENT_PROVIDER', 'local'),
                               'name': judge['name'], 'base_url': judge['base_url']},
             'asr_model_path': str(models/'speech_timestamp_prediction-v1-16k-offline'),
             'asr_device': env.get('BENCH_ASR_DEVICE', 'cpu'), 'asr_language': 'auto',
             'python': sys.executable,
             'pose': {'python': env.get('VISUALBENCH_POSE_PYTHON', sys.executable),
                      'model_path': str(models/'pose_landmarker_lite.task'),
                      'fps': 15., 'min_visibility': .5},
             'pointing': {'sampling_hz': 5.}, 'timeout_seconds': 7200}
    if path:
        path = Path(path).expanduser().resolve()
        raw = load_settings_file(path)
        if not isinstance(raw, dict):
            raise ValueError('config must be a mapping')
        overrides = copy.deepcopy(raw)
        asr = overrides.pop('asr', {})
        if not isinstance(asr, dict) or set(asr)-{'api_key', 'language', 'device', 'model_path'}:
            raise ValueError('asr supports api_key, language, device and model_path')
        for source, target in [('language', 'asr_language'), ('device', 'asr_device'),
                               ('model_path', 'asr_model_path')]:
            if source in asr:
                overrides[target] = asr[source]
        runtime_options(path)  # validate all CLI-only options
        runtime = overrides.pop('runtime', {})
        if 'timeout_seconds' in runtime:
            overrides['timeout_seconds'] = runtime['timeout_seconds']
        if set(overrides)-set(value):
            raise ValueError('config contains unknown evaluator settings')
        if asr.get('api_key') is not None:
            if not isinstance(asr['api_key'], str):
                raise ValueError('asr.api_key must be a string')
            env['DASHSCOPE_API_KEY'] = asr['api_key']

        # The primary judge is also the default for pointing, content, and quality.
        for k, v in overrides.items():
            if k in ('judge', 'avatar_judge', 'content_judge'):
                if not isinstance(v, dict):
                    raise ValueError(k+' must be a mapping')
                clean = dict(v)
                api_key = clean.pop('api_key', None)
                key_env = {'judge': 'BENCH_JUDGE_API_KEY',
                           'avatar_judge': 'BENCH_AVATAR_JUDGE_API_KEY',
                           'content_judge': 'BENCH_CONTENT_JUDGE_API_KEY'}[k]
                if api_key is not None:
                    if not isinstance(api_key, str):
                        raise ValueError(k+'.api_key must be a string')
                    env[key_env] = api_key
                    if k != 'content_judge':
                        clean['api_key_env'] = key_env
                    else:
                        clean['api_key_env'] = key_env
                overrides[k] = clean

        if 'judge' in overrides:
            # Keep separate model overrides optional; unspecified fields inherit from primary.
            overrides['avatar_judge'] = {
                **overrides['judge'], **overrides.get('avatar_judge', {})}
            content_defaults = {
                'provider': 'local',
                'name': overrides['judge'].get('name', judge['name']),
                'base_url': overrides['judge'].get('base_url', judge['base_url']),
                'api_key_env': overrides['judge'].get('api_key_env', 'BENCH_JUDGE_API_KEY')}
            overrides['content_judge'] = {
                **content_defaults, **overrides.get('content_judge', {})}
        for k, v in overrides.items():
            if isinstance(v, dict):
                value[k] = {**value.get(k, {}), **v}
            else:
                value[k] = v

        # Resolving a venv's interpreter symlink selects the base Python and
        # loses its installed dependencies. Only make interpreter paths absolute.
        value['python'] = str((path.parent/Path(value['python']).expanduser()).absolute())
        value['pose']['python'] = str((path.parent/Path(value['pose']['python']).expanduser()).absolute())
        value['asr_model_path'] = str((path.parent/Path(value['asr_model_path']).expanduser()).resolve())
        value['pose']['model_path'] = str((path.parent/Path(value['pose']['model_path']).expanduser()).resolve())
        for key in ('judge', 'avatar_judge', 'content_judge'):
            if value[key].get('key_file'):
                value[key]['key_file'] = str((path.parent/value[key]['key_file']).resolve())

    if value['pose']['fps'] != 15 or value['pose']['min_visibility'] != .5 or value['pointing']['sampling_hz'] != 5:
        raise ValueError('official protocol fixes pose fps/visibility and pointing sampling')
    return value


def build_config(suite,validation,output,config):
    output=Path(output).resolve();sources={};videos=[]
    bank=output/'inputs/standard_answers.json'
    entries=[{'source_id':c['source_id'],'question_id':c['question_id'],'question':c['prompt'],
              'standard_answer':suite['oracles'][c['case_id']]['standard_answer']} for c in suite['cases']]
    save(bank,{'version':'standard_answer_bank_v1','questions':entries})
    for c in suite['cases']:sources.setdefault(c['source_id'],{})[c['question_id']]=c['prompt']
    for i,row in enumerate(validation['rows']):
        c=suite['by_id'][row['case_id']]
        video={k:row[k] for k in ('model_id','scene_id','repeat_id','language','generation_status')}
        video.update(source_id=c['source_id'],question_id=c['question_id'])
        if row['generation_status']=='complete':
            reference=output/'inputs/references'/f'{i:06d}.json'
            entry=next(e for e in entries if (e['source_id'],e['question_id'])==(c['source_id'],c['question_id']))
            save(reference,make_reference({**video,'video_sha256':row['video_sha256']},entry,bank))
            video.update(video=row['video'],fact_reference=str(reference))
        else:video['error']=row['error']
        videos.append(video)
    raw={**copy.deepcopy(config),'version':batch.VERSION,'fact_reference_kind':'standard_answer','cohort_scope':'selected_videos',
         'sources':[{'id':sid,'questions':[{'id':qid,'text':text} for qid,text in qs.items()]} for sid,qs in sources.items()],
         'videos':videos,'stages':suite['protocol']['stages']}
    return batch.normalize_config(raw,output)


def mock_execute(directory,kind,payload,timeout,python):
    """Smoke only: dispatch all stages, with no fabricated model scores."""
    from presentation_bench.worker import STAGES
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    stage=payload['stage']
    if stage=='media':value={'evidence':'mock-no-asr-evidence','metrics':{},'mode':'mock'}
    else:value={'metrics':{name:result(reason='offline mock: no model scoring',
                unit='image_width/s^3' if name=='jerk' else 'score_0_to_100',
                direction='lower' if name=='jerk' else 'higher',details={'completion_rate':0,'mode':'mock'}) for name in STAGES[stage]},'mode':'mock'}
    save(directory/'mock_dispatch.json',{'stage':stage,'language':payload['settings']['asr_language'],'value':value})
    return value,False


def evaluate(suite,submission,output,config,*,allow_partial=False,language=None,resume=False,workers=1,mock=False,
             videos_dir=None,model_id=None,stage_retries=3):
    if type(stage_retries) is not int or stage_retries < 0:
        raise ValueError('stage_retries must be a non-negative integer')
    output=Path(output).resolve()
    if mock and suite['manifest']['suite']!='example':raise ValueError('mock execution is restricted to the example suite')
    if output.exists() and not resume:raise ValueError('output exists; --resume unchanged inputs or use a new directory')
    if (submission is None)==(videos_dir is None):raise ValueError('provide either submission or videos_dir')
    generated=None
    options={'allow_partial':allow_partial,'language':language,'default_language':config.get('asr_language','auto')}
    if videos_dir is not None:
        generated=scan_videos(suite,videos_dir,model_id)
        validation=validate_rows(suite,generated,output/'submission.jsonl',**options)
    else:
        if model_id is not None:raise ValueError('model_id is only used with videos_dir')
        validation=validate(suite,submission,**options)
    identity={'suite':suite['manifest']['suite'],'dataset_fingerprint':suite['fingerprint'],
        'dataset_version':suite['manifest']['dataset_version'],'protocol':suite['protocol'],
        'submission_sha256':validation['submission_sha256'],'video_identities':[
            {k:r.get(k) for k in ('model_id','case_id','scene_id','repeat_id','video_sha256','generation_status','language')} for r in validation['rows']],
        'settings':config,'allow_partial':allow_partial,'language_override':language,'mode':'mock' if mock else 'real'}
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.benchmark.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('benchmark run already active') from None
        prior=output/'run_config.json'
        if prior.exists() and load(prior)['identity']!=identity:raise ValueError('dataset/submission/settings changed; use a new run directory')
        if generated is not None:write_jsonl(output/'submission.jsonl',generated)
        save(output/'submission_validation.json',validation)
        if validation['status']!='passed':
            save(output/'run_status.json',{'status':'validation_failed','missing':len(validation['missing']),'invalid':len(validation['invalid'])})
            save(output/'summary.json',validation)
            (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Submission validation failed</h1><pre>'+html.escape(json.dumps(validation,ensure_ascii=False,indent=2))+'</pre>')
            raise ValueError('submission incomplete or invalid; see submission_validation.json; --allow-partial permits absent scenes only')
        cfg=build_config(suite,validation,output,config)
        if mock:
            models=output/'mock-assets';align=models/'aligner';align.mkdir(parents=True,exist_ok=True)
            for name in ('model.pt','config.yaml','tokens.json','seg_dict','am.mvn'):(align/name).write_bytes(b'mock only, never loaded')
            (models/'pose.task').write_bytes(b'mock only, never loaded')
            cfg['asr_model_path']=str(align);cfg['pose']['model_path']=str(models/'pose.task')
        save(prior,{'identity':identity,'effective_batch_config':cfg,'workers':workers,
                    'stage_retries':stage_retries})
        save(output/'run_status.json',{'status':'running','mode':identity['mode']})
        try:
            engine=output/'evaluation'
            attempts=[]
            for retry in range(stage_retries+1):
                status=batch.run(cfg,engine,workers=workers,
                    resume=retry>0 or (resume and (engine/'experiment.json').exists()),
                    execute=mock_execute if mock else None)
                attempts.append({'attempt':retry+1, **{key:status[key] for key in
                    ('status','failed_stages','cached_stages')}})
                summary=write_reports(output,suite,validation,cfg,identity['mode'])
                status={**status,'mode':identity['mode'],'coverage':summary['coverage'],
                        'report':str(output/'index.html'),
                        'automatic_retries':{'limit':stage_retries,'used':retry,'attempts':attempts}}
                if not status['failed_stages'] or retry==stage_retries:
                    save(output/'run_status.json',status)
                    return status
                delay=min(30,5*2**retry)
                save(output/'run_status.json',{**status,'status':'retrying',
                                              'next_retry_in_seconds':delay})
                print(f'Automatic stage retry {retry+1}/{stage_retries} in {delay}s: '
                      f'{status["failed_stages"]} failed stages; reusing completed stages.',flush=True)
                time.sleep(delay)
        except BaseException as exc:
            save(output/'run_status.json',{'status':'failed','mode':identity['mode'],'error':str(exc)})
            raise
