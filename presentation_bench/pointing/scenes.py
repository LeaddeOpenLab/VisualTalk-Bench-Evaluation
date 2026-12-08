"""PPT scene boundaries from PySceneDetect, without per-frame VLM checks."""

import time
from pathlib import Path
from presentation_bench.common.data import write_json


VERSION = 'histogram_constrained_page_identity_v4'
THRESHOLD = .003


def detect(frames, base, sampling_hz=5., threshold=THRESHOLD):
    import cv2
    import scenedetect
    from scenedetect import StatsManager
    from scenedetect.detectors import HistogramDetector
    if len(frames)<2 or any(b['time']<=a['time'] for a,b in zip(frames,frames[1:])):
        raise ValueError('scene detection requires ordered actual video frames')
    started=time.monotonic()
    cv2.setNumThreads(1)
    detector=HistogramDetector(threshold=threshold,min_scene_len=1)
    stats=StatsManager();detector.stats_manager=stats
    cuts=[]
    for i,frame in enumerate(frames):
        pixels=cv2.imread(str(Path(base)/frame['path']))
        if pixels is None: raise ValueError('cannot decode scene frame: '+frame['id'])
        h,w=pixels.shape[:2]
        pixels=cv2.resize(pixels,(480,round(h*480/w)))
        cuts.extend(detector.process_frame(i,pixels))
    key=detector.get_metrics()[0]
    scores=[]
    for i,frame in enumerate(frames):
        correlation=stats.get_metrics(i,[key])[0]
        scores.append({'frame_id':frame['id'],'time':frame['time'],
                       'histogram_difference':None if correlation is None else 1-correlation})
    return {'version':VERSION,'library':'PySceneDetect','library_version':scenedetect.__version__,
            'detector':'HistogramDetector','threshold':threshold,'min_scene_seconds':1/sampling_hz,
            'sampling_hz':sampling_hz,'frame_count':len(frames),'vlm_page_requests':0,
            'cuts':[{'index':i,'time':frames[i]['time'],
                     'boundary_interval':[frames[i-1]['time'],frames[i]['time']]} for i in sorted(set(cuts))],
            'scores':scores,'elapsed_seconds':round(time.monotonic()-started,3)}


def pages_from_cuts(frames, detection):
    """Never carry a target box across a detected cut or its first sample."""
    cuts=[r['index'] for r in detection['cuts']]
    bounds=[0,*cuts,len(frames)];pages=[];checks=[]
    scores={r['frame_id']:r.get('histogram_difference') for r in detection.get('scores',[])}
    for start,end in zip(bounds,bounds[1:]):
        if start:
            first=start
            while start<end and (start==first or
                    (scores.get(frames[start]['id']) or 0) >= detection.get('threshold',THRESHOLD)):
                checks.append({'frame_id':frames[start]['id'],'page_id':None,'state':'unknown',
                               'evidence':'scene transition still changing; do not reuse either page box'})
                start+=1
        if start>=end:continue
        page={'id':f'page_{len(pages):03d}','anchor':frames[start],'frames':frames[start:end]}
        pages.append(page)
        for i,f in enumerate(page['frames']):
            checks.append({'frame_id':f['id'],'page_id':page['id'],
                           'state':'reference' if i==0 else 'same_scene',
                           'evidence':'same histogram-detected scene; no per-frame semantic page claim'})
    by={r['frame_id']:r for r in checks}
    return pages,[by[f['id']] for f in frames]


def semantic_pages(client, frames, base, detection=None):
    """Check actual page content at 1 Hz; leave transition brackets unknown."""
    from bisect import bisect_left
    from presentation_bench.pointing.identity import assign_pages as compare_sequence
    sampled=[]
    for frame in frames:
        if not sampled or frame['time']-sampled[-1]['time']>=1.-1e-6:
            sampled.append(frame)
    if sampled[-1]['id']!=frames[-1]['id']:sampled.append(frames[-1])
    detection=detection or {'cuts':[]}
    cuts={c['index'] for c in detection['cuts']}
    scores={r['frame_id']:r.get('histogram_difference') for r in detection.get('scores',[])}
    transitions=set(cuts)
    for cut in cuts:
        i=cut+1
        while i<len(frames) and (scores.get(frames[i]['id']) or 0)>=detection.get('threshold',THRESHOLD):
            transitions.add(i);i+=1
    extra={j for i in transitions for j in (i-1,i,i+1) if 0<=j<len(frames)}
    ids={f['id'] for f in sampled}|{frames[i]['id'] for i in extra}
    sampled=[f for f in frames if f['id'] in ids]
    anchors,observations=compare_sequence(client,sampled,base)
    by={r['frame_id']:r for r in observations};times=[f['time'] for f in sampled]
    pages={p['id']:{**p,'frames':[]} for p in anchors};checks=[]
    indices={f['id']:i for i,f in enumerate(frames)}
    for index,frame in enumerate(frames):
        i=bisect_left(times,frame['time'])
        if i<len(sampled) and sampled[i]['id']==frame['id']:
            pid=by[frame['id']]['page_id']
        else:
            left=by[sampled[i-1]['id']]['page_id'];right=by[sampled[i]['id']]['page_id']
            crosses=any(indices[sampled[i-1]['id']]<c<=indices[sampled[i]['id']] for c in cuts)
            pid=left if left==right and not crosses else None
        if index in transitions:pid=None
        if pid is not None:pages[pid]['frames'].append(frame)
        checks.append({'frame_id':frame['id'],'page_id':pid,'state':'sampled_same_page' if pid else 'unknown',
                       'evidence':'semantic references plus cut neighbors; transitions and unconfirmed brackets are unknown'})
    confirmed=[]
    for page in pages.values():
        if not page['frames']:continue
        if page['anchor']['id'] not in {f['id'] for f in page['frames']}:
            page['anchor']=page['frames'][0]
        confirmed.append(page)
    return confirmed,checks,observations


def assign_pages(frames, base, progress=None, out=None, sampling_hz=5., client=None):
    detection=detect(frames,base,sampling_hz)
    if client is None:
        pages,checks=pages_from_cuts(frames,detection)
    else:
        pages,checks,observations=semantic_pages(client,frames,base,detection)
        detection.update(page_identity_sampling_hz=1.,page_identity_observations=observations,
                         vlm_page_requests='recorded in requests/page_check_*',
                         page_identity_method='1 Hz plus detected cut neighbors; transitions unknown; no reuse across unconfirmed cuts')
    detection['scene_count']=len(pages)
    detection['stable_references']=[{'page_id':p['id'],'frame_id':p['anchor']['id'],
                                    'time':p['anchor']['time']} for p in pages]
    detection['transition_frame_ids']=[r['frame_id'] for r in checks if r['page_id'] is None]
    if out is not None:write_json(Path(out)/'scene_detection.json',detection)
    print('Scene detection: '+str([c['time'] for c in detection['cuts']])+
          f' seconds; {len(pages)} pages; {detection["elapsed_seconds"]:.2f}s',flush=True)
    if progress:progress(len(frames),len(frames))
    return pages,checks
