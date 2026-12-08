"""Real example task inputs, synthetic MP4s, and explicitly unscored dispatch."""
from pathlib import Path
import subprocess
import sys
from .dataset import load_suite, write_jsonl
from .runner import evaluate, settings


def run(output,dataset=None):
    output=Path(output).resolve()
    if output.exists():raise ValueError('smoke output already exists; use a new directory')
    if dataset is None:
        candidates=[Path(__file__).resolve().parents[2]/'examples/official-mini',
                    Path(sys.prefix)/'share/visualtalkbench/examples/official-mini']
        dataset=next((p for p in candidates if (p/'manifest.json').is_file()),None)
        if dataset is None:raise ValueError('example missing; pass --dataset examples/official-mini')
    suite=load_suite(dataset)
    if suite['manifest']['suite']!='example':raise ValueError('smoke requires example suite')
    output.mkdir(parents=True);video=output/'synthetic output with spaces.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=96x64:rate=10:duration=1',
        '-f','lavfi','-i','sine=frequency=440:sample_rate=16000:duration=1','-c:v','libx264','-threads','1',
        '-c:a','aac','-shortest',str(video)],check=True)
    rows=[{'case_id':c['case_id'],'scene_id':s['scene_id'],'model_id':'offline-smoke','video':video.name}
          for c in suite['cases'] for s in c['scenes']]
    path=output/'submission.jsonl';write_jsonl(path,rows)
    status=evaluate(suite,path,output/'results',settings(),mock=True)
    return {**status,'pipeline_test':'passed','model_scoring_performed':False,'submission':str(path)}
