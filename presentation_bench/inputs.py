"""Prepare model-independent video manifests with supplied standard answers."""

import argparse
import json
from pathlib import Path
from presentation_bench.execution import save
from presentation_bench.common.media import sha256
from presentation_bench.content.references import BANK_VERSION, make_reference
from presentation_bench.batch import normalize_config
from presentation_bench.content.facts import VERSION as FACT_PROTOCOL


def prepare(manifest, output, judge_model, judge_url, provider='local'):
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    value = json.loads(manifest.read_text(encoding='utf-8'))
    rows = value.get('videos')
    if value.get('version') != 'visualbench_inputs_v1' or not isinstance(rows, list) or not rows:
        raise ValueError('manifest requires visualbench_inputs_v1 and nonempty videos')
    documents, answers, videos = {}, {}, []
    for row in rows:
        for key in ('model_id', 'source_id', 'question_id', 'question', 'standard_answer', 'video'):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError('each video requires nonempty '+key)
        key = (row['source_id'], row['question_id'])
        entry = {k: row[k] for k in ('source_id', 'question_id', 'question', 'standard_answer')}
        if key in answers and answers[key] != entry:
            raise ValueError('models must share the same question and standard answer: '+str(key))
        answers[key] = entry
        documents.setdefault(row['source_id'], {})[row['question_id']] = row['question']
        video = (manifest.parent/row['video']).resolve()
        record = {'source_id': row['source_id'], 'question_id': row['question_id'], 'video_sha256': sha256(video)}
        reference_path = output/'references'/f'{len(videos):06d}.json'
        result = {'model_id':row['model_id'], 'source_id':row['source_id'], 'question_id':row['question_id'],
                  'language':row.get('language',value.get('asr_language','zh')),
                  'repeat_id':row.get('repeat_id', 1), 'video':str(video), 'fact_reference':str(reference_path)}
        if row.get('reference'):
            raise ValueError('visual quality v3 is reference-free; remove reference')
        for field in ('evidence',):
            if row.get(field):
                target = (manifest.parent/row[field]).resolve()
                if not target.is_file():
                    raise ValueError(field+' file missing: '+str(target))
                result[field] = str(target)
        if row.get('scene_id'):
            result['scene_id'] = row['scene_id']
        videos.append((result, record, entry, reference_path))
    cfg = {'version':'visualbench_batch_v1', 'fact_reference_kind':'standard_answer',
           'asr_language':value.get('asr_language','zh'),
           'cohort_scope':'selected_videos', 'stages':value.get('stages', ['shared_content', 'pointing', 'avatar_quality', 'jerk']),
           'sources':[{'id':source, 'questions':[{'id':qid, 'text':q} for qid,q in questions.items()]}
                        for source,questions in documents.items()],
           'videos':[r[0] for r in videos],
           'content_judge':{'provider':provider, 'name':judge_model, 'base_url':judge_url,
                            'fact_review_protocol':FACT_PROTOCOL, 'fact_review_workers':4, 'observation_workers':1}}
    # Check duplicate cases and reference/stage constraints before creating outputs.
    normalize_config(cfg, output)
    output.mkdir(parents=True, exist_ok=False)
    bank = output/'standard_answers.json'
    save(bank, {'version':BANK_VERSION, 'questions':list(answers.values())})
    for _, record, entry, reference_path in videos:
        save(reference_path, make_reference(record, entry, bank))
    save(output/'config.json', cfg)
    return output/'config.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--judge-model', required=True)
    parser.add_argument('--judge-base-url', required=True)
    parser.add_argument('--provider', choices=['local', 'gemini'], default='local',
                        help='local = OpenAI-compatible transport; gemini = native Vertex transport')
    args = parser.parse_args()
    try:
        print(prepare(args.manifest, args.output, args.judge_model, args.judge_base_url, args.provider))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f'input error: {exc}\n')


if __name__ == '__main__':
    main()

