"""Export the existing frozen final100 cohort; never select or synthesize tasks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from presentation_bench.benchmark.dataset import write_jsonl, load_suite
from presentation_bench.benchmark.protocol import current
from presentation_bench.common.data import load, digest
from presentation_bench.common.media import sha256
from presentation_bench.execution import save


def export(source,output):
    source,output=Path(source).resolve(),Path(output).resolve()
    if output.exists():raise ValueError('output already exists; preserve frozen releases')
    manifest=load(source/'manifest.json');bank=load(source/'standard_answers.json')['questions']
    raw={r['sample_id']:r for r in (json.loads(line) for line in (source/'baseline_inputs.jsonl').read_text().splitlines())}
    answers={(r['source_id'],r['question_id']):r for r in bank}
    if len(bank)!=len(answers) or len(raw)!=100 or len(manifest['questions'])!=100:raise ValueError('frozen 100-request cohort required')
    assets={};cases=[];oracles=[]
    def asset(path,kind,expected=None):
        if expected and sha256(path)!=expected:raise ValueError('original input hash mismatch: '+path.name)
        checksum=sha256(path);aid='sha256:'+checksum
        target='assets/'+checksum+path.suffix.lower()
        if aid not in assets:
            (output/'assets').mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,output/target)
            assets[aid]={'asset_id':aid,'path':target,'sha256':checksum,'size_bytes':path.stat().st_size,
                         'kind':kind,'urls':[]}
        return aid
    for q in manifest['questions']:
        cid=q['sample_id'];original=raw[cid];a=answers[q['source_id'],q['question_id']]
        if original['question']!=q['question'] or a['question']!=q['question']:raise ValueError('frozen question mismatch')
        material=source/q['material_directory']
        if sha256(material/'answer.json')!=q['script_sha256']:raise ValueError('frozen scene definitions changed')
        # Historical generated headlines can disclose answers (amounts/rankings).
        # Only the frozen scene identities/order are generation constraints.
        scenes=[{'scene_id':s['scene_id'],'ordinal':i+1}
                for i,s in enumerate(s for s in manifest['scenes'] if (s['source_id'],s['question_id'])==(q['source_id'],q['question_id']))]
        if len(scenes)!=q['expected_clips']:raise ValueError('frozen scene roster differs')
        refs=[]
        if q['input_pdf']:refs.append(asset(source/q['input_pdf'],'source_pdf',a.get('source_pdf_sha256')))
        avatar=asset(material.parent/'avatar.png','avatar_reference',q['avatar_sha256'])
        cases.append({'case_id':cid,'source_id':q['source_id'],'question_id':q['question_id'],
            'domain':q['domain'],'language':q['language'],'subject':q['subject'],'prompt':q['question'],
            'reference_assets':refs,'avatar_asset':avatar,'scene_count':len(scenes),'scenes':scenes,
            'constraints':{'output_language':q['language'],'scene_count':len(scenes)},
            'provenance':{'cohort':'final100_20261112','baseline_input_sha256':digest(original),
                          'scene_definitions_source':'frozen manifest IDs and order only'}})
        fields=('standard_answer','key_points','conditions','evidence','review_status','human_verified',
                'reference_basis','external_sources_verified','model','version')
        oracles.append({'case_id':cid,'question':q['question'],**{k:a[k] for k in fields if k in a},
                        'original_answer_record_sha256':digest(a)})
    write_jsonl(output/'cases.jsonl',cases);write_jsonl(output/'oracles.jsonl',oracles)
    # JSON is a YAML 1.2 subset, accepted by all supported YAML readers.
    save(output/'protocol.yaml',current())
    value={'schema_version':'visualtalkbench_dataset_v1','suite':'official-100','dataset_version':'1.0.0',
        'counts':{'requests':len(cases),'scenes':sum(c['scene_count'] for c in cases),'domains':dict(Counter(c['domain'] for c in cases))},
        'files':{n:sha256(output/n) for n in ('cases.jsonl','oracles.jsonl','protocol.yaml')},
        'assets':list(assets.values()),'provenance':{'cohort':'final100_20261112',
            'source_files':{n:sha256(source/n) for n in ('manifest.json','baseline_inputs.jsonl','selection.json','standard_answers.json')},
            'selection_policy':load(source/'selection.json')['policy']},
        'release_notes':['Independent answers are model-reviewed, not human-verified.',
                         'Original source PDFs and prepared avatar images retain their original rights.',
                         'No public hosting URL has been assigned; local asset archive is supplied.',
                         'Scene IDs/order come from the frozen roster; generated headlines, narration, target boxes and judge labels are excluded from generation inputs.']}
    save(output/'manifest.json',value)
    load_suite(output)
    return value['counts']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(json.dumps(export(args.source,args.output)))
