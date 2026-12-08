"""Map arbitrary local MP4 paths onto frozen requests and scenes."""
from pathlib import Path
from presentation_bench.common.media import probe, run, sha256
from .dataset import jsonl, text
from .tasks import video_path
import hashlib
import json
import os


def validate(suite,path,*,allow_partial=False,language=None,default_language='auto'):
    path=Path(path).resolve();rows=jsonl(path)
    value=validate_rows(suite,rows,path,allow_partial=allow_partial,language=language,default_language=default_language)
    value['submission_sha256']=sha256(path)
    return value


def scan_videos(suite,directory,model_id=None):
    directory=Path(directory).expanduser().resolve()
    if not directory.is_dir():raise ValueError('videos directory does not exist: '+str(directory))
    model=text(model_id if model_id is not None else directory.name,'model_id')
    expected={video_path(c['case_id'],s['scene_id']):(c['case_id'],s['scene_id'])
              for c in suite['cases'] for s in c['scenes']}
    found={}
    for path in sorted(directory.rglob('*')):
        if not path.is_file() or path.suffix.lower()!='.mp4':continue
        relative=path.relative_to(directory).with_suffix('.mp4').as_posix()
        if relative not in expected:
            raise ValueError('unmatched MP4: '+str(path.relative_to(directory))+
                             '; use <case_id>/<scene_id>.mp4 from tasks export, or --submission')
        if relative in found:raise ValueError('duplicate video for task scene: '+relative)
        found[relative]=path.resolve()
    if not found:raise ValueError('no MP4 videos found in '+str(directory))
    # Frozen roster order makes repeated scans stable for --resume.
    return [{'case_id':cid,'scene_id':sid,'model_id':model,'video':str(found[name])}
            for name,(cid,sid) in expected.items() if name in found]


def validate_rows(suite,rows,path,*,allow_partial=False,language=None,default_language='auto'):
    path=Path(path).resolve()
    if not rows:raise ValueError('submission is empty')
    found={};models={};errors=[]
    for row in rows:
        if set(row)-{'case_id','scene_id','model_id','video','repeat_id','language'}:raise ValueError('unexpected submission field; questions and answers come from the dataset')
        cid=row.get('case_id');scene=row.get('scene_id');model=text(row.get('model_id'),'model_id')
        if cid not in suite['by_id']:raise ValueError('unknown case_id: '+str(cid))
        case=suite['by_id'][cid]
        if scene not in {s['scene_id'] for s in case['scenes']}:raise ValueError('unknown scene_id: '+str(scene))
        repeat=row.get('repeat_id',1)
        if type(repeat) is not int or repeat<1:raise ValueError('repeat_id must be a positive integer')
        key=(model,cid,scene,repeat)
        if key in found:raise ValueError('duplicate model/case/scene/repeat: '+str(key))
        effective=language or row.get('language',default_language)
        if effective not in ('auto','zh','en'):raise ValueError('language must be auto/zh/en')
        video=(path.parent/text(row.get('video'),'video')).resolve()
        record={**row,'repeat_id':repeat,'video':str(video),'language':effective,'generation_status':'complete'}
        try:
            if not video.is_file():raise ValueError('video file does not exist')
            if video.suffix.lower()!='.mp4':raise ValueError('submission video must be MP4 (any filename)')
            info=probe(video)
            run([os.environ.get('BENCH_FFMPEG','ffmpeg'),'-v','error','-xerror','-nostdin','-threads','1',
                 '-i',str(video),'-f','null','-'])
            record.update(video_sha256=sha256(video),media=info)
        except (OSError,ValueError) as exc:
            record.update(generation_status='missing' if not video.is_file() else 'failed',error=str(exc))
            errors.append({k:record[k] for k in ('model_id','case_id','scene_id','repeat_id','error')})
        found[key]=record;models[model]=max(models.get(model,1),repeat)
    missing=[]
    for model in sorted(models):
        repeats=models[model]
        for c in suite['cases']:
            for s in c['scenes']:
                for repeat in range(1,repeats+1):
                    key=(model,c['case_id'],s['scene_id'],repeat)
                    if key not in found:
                        record={'model_id':model,'case_id':c['case_id'],'scene_id':s['scene_id'],'repeat_id':repeat,
                                'language':language or default_language,'generation_status':'missing','error':'scene absent from submission'}
                        found[key]=record;missing.append(record)
    complete=sum(r['generation_status']=='complete' for r in found.values())
    return {'status':'passed' if not errors and (allow_partial or not missing) else 'failed',
        'allow_partial':allow_partial,'expected_scenes':len(found),'submitted_scenes':len(rows),
        'valid_scenes':complete,'missing':missing,'invalid':errors,'rows':list(found.values()),
        'submission_sha256':hashlib.sha256(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n'
                                                   for r in rows).encode('utf-8')).hexdigest(),'source':str(path)}
