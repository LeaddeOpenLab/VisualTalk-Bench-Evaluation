"""Versioned generation tasks, private evaluation oracles, and hashed assets."""
import json
import os
from pathlib import Path
import re
import sys
from urllib.request import urlopen
from urllib.parse import urljoin, urlparse

from presentation_bench.common.data import load, digest
from presentation_bench.common.media import sha256
from .protocol import DOMAINS, current


def jsonl(path):
    rows=[]
    for n,line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(),1):
        if not line.strip():continue
        try:row=json.loads(line)
        except ValueError as exc:raise ValueError(f'{Path(path).name}:{n}: invalid JSON') from exc
        if not isinstance(row,dict):raise ValueError(f'{Path(path).name}:{n}: expected object')
        rows.append(row)
    return rows


def write_jsonl(path,rows):
    Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows),encoding='utf-8')


def resolve_suite(suite='official-100',root=None):
    if root:return Path(root).expanduser().resolve()
    direct=Path(suite).expanduser()
    if direct.is_dir():return direct.resolve()
    configured=os.environ.get('VISUALTALKBENCH_DATA')
    base=Path(configured).expanduser() if configured else None
    candidates=([base/'v1'/suite,base/suite] if base else [])+[
                Path.cwd()/'benchmark/v1'/suite,Path(__file__).resolve().parents[2]/'benchmark/v1'/suite,
                Path(sys.prefix)/'share/visualtalkbench/benchmark/v1'/suite]
    for path in candidates:
        if (path/'manifest.json').is_file():return path.resolve()
    raise ValueError('dataset not found; unpack the data release or use --dataset PATH / VISUALTALKBENCH_DATA')


def local(root,name):
    if not isinstance(name,str) or not name or Path(name).is_absolute():raise ValueError('asset path must be relative')
    path=(root/name).resolve()
    if not path.is_relative_to(root):raise ValueError('asset path escapes dataset')
    return path


def text(value,label):
    if not isinstance(value,str) or not value.strip():raise ValueError(label+' must be nonempty text')
    return value


def load_suite(root,*,verify_assets=True):
    root=Path(root).resolve();manifest=load(root/'manifest.json')
    if manifest.get('schema_version')!='visualtalkbench_dataset_v1':raise ValueError('unsupported dataset schema')
    if manifest.get('suite') not in ('official-100','example'):raise ValueError('unsupported suite')
    for name in ('cases.jsonl','oracles.jsonl','protocol.yaml'):
        if sha256(root/name)!=manifest.get('files',{}).get(name):raise ValueError('dataset checksum mismatch: '+name)
    import yaml
    protocol=yaml.safe_load((root/'protocol.yaml').read_text())
    if protocol!=current():raise ValueError('dataset scoring protocol differs from installed evaluator; use matching release')
    cases=jsonl(root/'cases.jsonl');oracles=jsonl(root/'oracles.jsonl')
    if not cases:raise ValueError('empty dataset')
    by={};pairs=set();counts={d:0 for d in DOMAINS}
    allowed={'case_id','source_id','question_id','domain','language','prompt','reference_assets','avatar_asset',
             'scene_count','scenes','constraints','provenance','subject'}
    assets={}
    for a in manifest.get('assets',[]):
        aid=text(a.get('asset_id'),'asset_id');path=local(root,a['path'])
        if aid in assets or not re.fullmatch(r'[0-9a-f]{64}',a.get('sha256','')):raise ValueError('duplicate/invalid asset identity')
        if not a['path'].startswith('assets/'):raise ValueError('assets must live under assets/')
        if verify_assets and (not path.is_file() or sha256(path)!=a['sha256']):raise ValueError('missing or changed asset: '+a['path']+'; run dataset download or unpack assets')
        assets[aid]=a
    for c in cases:
        cid=text(c.get('case_id'),'case_id')
        if cid in by or set(c)-allowed:raise ValueError('duplicate case or non-generation fields in cases.jsonl: '+cid)
        pair=(text(c.get('source_id'),'source_id'),text(c.get('question_id'),'question_id'))
        if pair in pairs:raise ValueError('duplicate source/question request')
        pairs.add(pair);by[cid]=c
        if c.get('domain') not in DOMAINS:raise ValueError('unknown domain')
        counts[c['domain']]+=1
        if c.get('language') not in ('zh','en'):raise ValueError('official task language must be zh/en')
        if c['language']!=('en' if c['domain']=='education_en' else 'zh'):raise ValueError('domain/task language mismatch')
        text(c.get('prompt'),'prompt')
        scenes=c.get('scenes',[]);ids=[text(s.get('scene_id'),'scene_id') for s in scenes]
        if not ids or len(ids)!=len(set(ids)) or type(c.get('scene_count')) is not int or c['scene_count']!=len(ids):raise ValueError('scene count/IDs mismatch: '+cid)
        if manifest['suite']=='official-100' and len(ids)!=DOMAINS[c['domain']][1]:raise ValueError('official scene count mismatch: '+cid)
        if any(set(s)-{'scene_id','ordinal'} for s in scenes):raise ValueError('scene definitions must not contain generated answer titles or oracle annotations')
        if [s.get('ordinal') for s in scenes]!=list(range(1,len(scenes)+1)):raise ValueError('scene order must match the frozen roster')
        if not isinstance(c.get('constraints'),dict):raise ValueError('generation constraints required')
        if set(c['constraints'])-{'output_language','scene_count'}:raise ValueError('unsupported generation constraint')
        if c['constraints']!={'output_language':c['language'],'scene_count':len(ids)}:raise ValueError('constraint identity mismatch')
        refs=c.get('reference_assets')
        if not isinstance(refs,list):raise ValueError('reference_assets must be a list')
        if c['domain']=='finance' and not refs:raise ValueError('financial case needs its source PDF')
        for aid in [*refs,c.get('avatar_asset')]:
            if aid not in assets:raise ValueError('unknown generation asset: '+str(aid))
    oracle_by={}
    for o in oracles:
        cid=o.get('case_id')
        if cid not in by or cid in oracle_by:raise ValueError('unknown/duplicate oracle case_id')
        if o.get('question')!=by[cid]['prompt']:raise ValueError('oracle question differs from case')
        text(o.get('standard_answer'),'standard_answer');oracle_by[cid]=o
    if set(oracle_by)!=set(by):raise ValueError('missing evaluation oracles')
    scenes=sum(c['scene_count'] for c in cases)
    if manifest.get('counts')!={'requests':len(cases),'scenes':scenes,'domains':counts}:raise ValueError('manifest counts mismatch')
    if manifest['suite']=='official-100' and (counts!={d:n for d,(n,_) in DOMAINS.items()} or scenes!=140):raise ValueError('Official-100 requires 20/40/40 requests and 140 scenes')
    return {'root':root,'manifest':manifest,'cases':cases,'by_id':by,'oracles':oracle_by,'assets':assets,
            'protocol':protocol,'fingerprint':digest({'manifest':manifest,'manifest_sha256':sha256(root/'manifest.json')})}


def download_assets(root,base_url=None):
    suite=load_suite(root,verify_assets=False)
    downloaded=0
    for a in suite['assets'].values():
        path=local(suite['root'],a['path'])
        if path.is_file() and sha256(path)==a['sha256']:continue
        urls=a.get('urls',[]) or ([urljoin(base_url.rstrip('/')+'/',a['path'])] if base_url else [])
        if not urls:raise ValueError('no published download URL for '+a['path']+'; unpack the supplied assets archive or pass --base-url')
        url=urls[0]
        if urlparse(url).scheme not in ('https','http'):raise ValueError('asset download requires HTTP(S)')
        path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.download')
        try:
            with urlopen(url,timeout=120) as source,temporary.open('wb') as target:
                while block:=source.read(1024*1024):target.write(block)
            if sha256(temporary)!=a['sha256']:raise ValueError('download checksum mismatch: '+a['path'])
            temporary.replace(path);downloaded+=1
        finally:
            temporary.unlink(missing_ok=True)
    load_suite(root)
    return {'status':'passed','downloaded_assets':downloaded}
