from fractions import Fraction
import json
import math
import os
from pathlib import Path
import time
from urllib.parse import urlparse
from presentation_bench.common.judge import Recorder
from presentation_bench.common.media import extract, probe, sha256
from presentation_bench.common.data import write_json
from presentation_bench.pointing.scoring import evaluate as highlight_evaluate, VERSION as B_VERSION, WEIGHTS
from presentation_bench.pointing.identity import MATCHING_VERSION
from presentation_bench.pointing import speech as pointing_video_speech
from presentation_bench.pointing import binding as pointing_binding
from presentation_bench.pointing import refine as pointing_speech_refine
from presentation_bench.pointing import scenes as pointing_scene
from presentation_bench.pointing import grounding as pointing_grounding
from presentation_bench.common.qwen_asr import DEFAULT_ALIGNER
from presentation_bench.common.asr import current_evidence
from presentation_bench.pointing import VERSION


DEFAULT_ASR_MODEL = DEFAULT_ALIGNER


def progress(out, stage, **extra):
    write_json(out/'run_status.json',{'status':'processing','stage':stage,**extra})
    print(stage+': '+json.dumps(extra,ensure_ascii=False),flush=True)


def prepare_media(video, out, hz, evidence_path, asr_model):
    path = out/'media/evidence.json'
    if path.exists():
        evidence = json.loads(path.read_text())
        if evidence['video_sha256']!=sha256(video):
            raise ValueError('saved media belongs to another video')
    else:
        info = probe(video)
        evidence = extract(video,path.parent,1/hz,math.ceil(info['duration']*hz)+3,
                           True,info['width'],True)
    if not current_evidence(evidence,asr_model):
        if evidence_path:
            prior = json.loads(Path(evidence_path).read_text())
            if prior['video_sha256']!=evidence['video_sha256'] or prior['audio_sha256']!=evidence['audio_sha256']:
                raise ValueError('ASR cache must belong to the same video and decoded audio')
            if sha256(Path(evidence_path).parent/prior['audio'])!=prior['audio_sha256']:
                raise ValueError('cached ASR audio changed')
            if not current_evidence(prior,asr_model):
                raise ValueError('supplied evidence alignment identity changed; use fresh evidence in a new run directory')
            evidence.update(transcript=prior.get('transcript',[]),asr=prior.get('asr'))
            write_json(path,evidence)
        if not current_evidence(evidence,asr_model):
            from presentation_bench.common.asr import transcribe_utterances
            evidence = transcribe_utterances(path,asr_model)
    fps = float(Fraction(evidence['media']['fps']))
    frames = [{**f,'path':str((path.parent/f['path']).resolve()),
               'original_frame_index':round(f['time']*fps)} for f in evidence['frames']]
    if (frames[0]['time']>1/hz or evidence['media']['duration']-frames[-1]['time']>1/hz+1e-6 or
            any(b['time']-a['time']>1/hz+1/fps+1e-6 for a,b in zip(frames,frames[1:]))):
        raise ValueError('full-video sampling has uncovered temporal gaps')
    return {'video':str(Path(video).resolve()),'video_sha256':evidence['video_sha256'],
            'duration':evidence['media']['duration'],'source_fps':fps,'sampling_hz':hz,
            'sampling':{'hz':hz,'method':'uniform decoded original PTS; includes actual last frame'},
            'window_start':0.,'window_end_exclusive':evidence['media']['duration'],
            'frames':frames,'audio_only_context':evidence['transcript'],
            'asr_evidence':str(path.resolve()),'asr_evidence_sha256':sha256(path)}


def segment_frames(segment, frames):
    return [f for f in frames if segment['start'] <= f['time'] < segment['end']]


def run(video, output, model='Qwen/Qwen3-VL-8B-Instruct', base_url='http://127.0.0.1:8008/v1',
        sampling_hz=5., evidence_path=None, asr_model=None, resume=False):
    from presentation_bench.common.qwen_asr import aligner_path
    asr_model=aligner_path(asr_model)
    if not math.isfinite(sampling_hz) or sampling_hz<=0:
        raise ValueError('positive sampling frequency required')
    out = Path(output).resolve()
    if out.exists() and not resume:
        raise ValueError('output already exists; use --resume for the same run')
    out.mkdir(parents=True,exist_ok=True)
    config = {'version':VERSION,'video':str(Path(video).resolve()),'video_sha256':sha256(video),
              'model':model,'base_url':base_url,'sampling_hz':sampling_hz,
              'asr_model':str(Path(asr_model).resolve()),'computed_branches':['B'],
              'page_detection':pointing_scene.VERSION,'target_matching':MATCHING_VERSION,
              'target_binding':pointing_binding.VERSION}
    config['target_grounding'] = pointing_grounding.VERSION
    config['speech_segmentation'] = pointing_video_speech.VERSION
    from presentation_bench.common.qwen_asr import alignment_identity, language
    config.update(language=language(),alignment_identity=alignment_identity(asr_model),
                  scoring_version=B_VERSION)
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=config:
        raise ValueError('resume requires identical video, models and sampling settings')
    write_json(out/'config.json',config)
    key = os.environ.get('BENCH_JUDGE_API_KEY') or ('local' if urlparse(base_url).hostname in ('localhost','127.0.0.1','::1') else '')
    if not key: raise ValueError('BENCH_JUDGE_API_KEY required')
    client = Recorder(out/'requests',model,base_url,key,timeout=600)
    began = time.monotonic()
    try:
        progress(out,'full_video_media')
        manifest = prepare_media(video,out,sampling_hz,evidence_path,asr_model)
        write_json(out/'manifest.json',manifest)
        def cached(name, fn):
            path=out/name
            if path.exists(): return json.loads(path.read_text())
            value=fn();write_json(path,value);return value
        progress(out,'automatic_speech_segments',utterances=len(manifest['audio_only_context']))
        plan = cached('speech_plan.json',lambda:pointing_video_speech.freeze(client,manifest['audio_only_context']))
        plan = cached('refined_speech_plan.json',lambda:pointing_speech_refine.refine(client,manifest,plan,out))
        spoken = pointing_video_speech.frame_targets(plan,manifest['frames'])
        write_json(out/'speech_targets.json',spoken)
        progress(out,'fixed_page_targets',target_segments=sum(s['kind']=='target' for s in plan))
        targets = cached('targets.json',lambda:pointing_grounding.fixed_targets(client,manifest,Path('/'),spoken,out,
                            page_assigner=lambda fs,base,callback:pointing_scene.assign_pages(
                                fs,base,callback,out,sampling_hz,client=client)))
        targets = cached('bound_targets.json', lambda: pointing_binding.resolve(client,manifest,plan,targets,out))
        write_json(out/'targets.json',targets)
        target_by={t['frame_id']:t for t in targets}
        segments=[]
        for segment in plan:
            fs=segment_frames(segment,manifest['frames'])
            directory=out/'segments'/segment['id'];directory.mkdir(parents=True,exist_ok=True)
            progress(out,'primary_b_scoring',segment=segment['id'],start=segment['start'],end=segment['end'])
            target_rows=[target_by[f['id']] for f in fs]
            if not fs or not any(t['status']=='located' for t in target_rows):
                b=pointing_binding.unresolved_judgment(target_rows)
            else:
                speech={'status':'resolved','identity':segment['identity']}
                m={**manifest,'frames':fs,'window_start':segment['start'],'window_end_exclusive':segment['end']}
                bdir=directory/'highlight'
                state_path=bdir/'run_status.json'
                state=json.loads(state_path.read_text()) if state_path.exists() else {}
                if (state.get('status')=='complete' and sha256(bdir/'result.json')==state.get('result_sha256')
                        and json.loads((bdir/'result.json').read_text()).get('version') == B_VERSION):
                    b=json.loads((bdir/'result.json').read_text())
                else:
                    branch=Recorder(bdir/'requests',model,base_url,key,timeout=600)
                    b=highlight_evaluate(branch,m,Path('/'),target_rows,speech,bdir)
                b={**b,'run_dir':str(bdir)}
            entry={**segment,'frames':[f['id'] for f in fs],'B':b,
                   'matched_body_texts':pointing_binding.matched_body_texts(target_rows),
                   'located_target_frames':sum(t['status']=='located' for t in target_rows)}
            write_json(directory/'scores.json',entry);segments.append(entry)
        summary={'B':{s:sum(g['B']['status']==s for g in segments)
                      for s in ('hit','near','miss','not_pointing','unknown','not_applicable')}}
        catalog_file=out/'bar_candidates.json'
        catalogs=json.loads(catalog_file.read_text()) if catalog_file.exists() else {}
        catalog_uncertainty={'policy':'confirmed_identity_only_with_audit_v1',
            'audited_reference_frames':sum('catalog_unconfirmed' in p for p in catalogs.values()),
            'reference_frames_with_unconfirmed':sum(bool(p.get('catalog_unconfirmed')) for p in catalogs.values()),
            'unconfirmed_candidate_observations':sum(len(p.get('catalog_unconfirmed',[])) for p in catalogs.values()),
            'evidence':str(catalog_file)}
        result={'version':VERSION,'video':manifest['video'],'video_sha256':manifest['video_sha256'],
                'duration':manifest['duration'],'sampling_hz':sampling_hz,'sampling':manifest['sampling'],
                'frame_count':len(manifest['frames']),'observed_frames':len(manifest['frames']),
                'speech_segments':segments,'excluded_speech':[],
                'unindicated_policy':'record_only_pending_scoring_decision',
                'summary':summary,'catalog_uncertainty':catalog_uncertainty,'elapsed_seconds':round(time.monotonic()-began,2),
                'scene_detection':json.loads((out/'scene_detection.json').read_text()) if (out/'scene_detection.json').exists() else None,
                'primary_branch':'B', 'computed_branches':['B'], 'score_weights':WEIGHTS,
                'scope':'B only, full video, uniform sampled frames; speech-derived segments; no manual windows',
                'implementation_sha256':{n:sha256(Path(__file__).with_name(n+'.py')) for n in
                    ('evaluate','speech','scoring','scenes','identity','binding','refine','grounding')}}
        write_json(out/'result.json',result)
        write_json(out/'run_status.json',{'status':'complete','result_sha256':sha256(out/'result.json')})
        from presentation_bench.pointing.report import publish_report
        path=publish_report(out)
        print('Report: '+str(path),flush=True)
        return result
    except Exception as exc:
        prior=json.loads((out/'run_status.json').read_text())
        write_json(out/'run_status.json',{**prior,'status':'failed','reason':str(exc)})
        raise

