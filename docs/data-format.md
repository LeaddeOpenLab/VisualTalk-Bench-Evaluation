# Official-100 data format

The release projects the existing `final100_20261112` frozen cohort: 20 finance requests (three scenes each), 40 Chinese educational requests and 40 English educational requests (one scene each). Finance selection was based on availability, not random sampling. Chinese education has ten requests each in math, physics, chemistry and biology; English education has five per subject across eight subjects. Full selection provenance is hashed in `manifest.json`.

```text
benchmark/v1/official-100/
  cases.jsonl
  oracles.jsonl
  manifest.json
  protocol.yaml
  assets/
```

`cases.jsonl` is the generation input. Its stable `case_id` is the original `source_id/question_id`. Each object has `domain`, `language`, exact original `prompt`, `reference_assets`, `avatar_asset`, `scene_count`, ordered `scenes` (`scene_id`, `ordinal`), and the original language/count constraints. Asset IDs resolve through the manifest. Only scene IDs/order/count are projected from the frozen roster. Historical generated headlines can reveal answers, so they are excluded together with narration, chart values, correct pointing boxes and judge labels. The Agent chooses the scene content based on the original question and source materials. For educational tasks there is no source PDF: the original topic/question and avatar image are the generation input. This export does not fabricate textbook sources or enforce the old generated script on new agents.

`oracles.jsonl` is evaluator-only input, keyed by `case_id`, with the exact independent `standard_answer` and `question`, key points, conditions, evidence and original review provenance. The adapter passes the same question-level standard answer to the existing speech and visual correctness evaluator. Do not give this file to the generating Agent. Separation is a data contract, not an access-control barrier: the open release contains both files.

`manifest.json` records dataset/schema versions, exact counts, SHA-256 hashes of cases/oracles/protocol, and each asset's ID, relative path, size, hash, kind and optional download URLs. The release contains 28 unique required assets (source PDFs and prepared avatar images), about 18.3 MB uncompressed. No reference video, generated slide, audio, private filesystem path or evaluator credential is required for generation. All paths stay under the dataset directory. The original documents/images retain their original rights; the code's Apache licence does not relicense source materials.

The complete Official-100 dataset is included in Git, the source archive and the wheel: 16 PDFs and 12 avatar images, about 18.3 MB total. The Git ignore rules explicitly allow this official asset directory. Cloning the repository or extracting the source release is sufficient; Hugging Face and a separate asset download are optional. For optional mirrors, `dataset download --base-url URL` can fetch missing assets from `URL/<manifest path>` with SHA-256 verification; individual asset `urls` take precedence.

`protocol.yaml` freezes the installed scoring protocols, stages, sampling, pose thresholds, units, unknown rules and aggregation. It is serialized as JSON (a YAML 1.2 subset) for deterministic portable parsing. A changed scoring protocol is rejected rather than silently accepted. There are five dimensions and seven existing result columns: speech/visual Content Factuality stay separate; Pointing Rate is supplementary. No new combined score or Lip-sync is introduced.

## Submission

Each line of `submission.jsonl` is `{case_id, scene_id, model_id, video, repeat_id? , language?}`. Paths are relative to the submission file, independent of the shell directory; MP4 filenames can be arbitrary. The identity is `(model_id, case_id, scene_id, repeat_id)`. `repeat_id` starts at 1. For multiple models/repeats, the full Cartesian cohort through the largest submitted repeat ID is required; gaps are reported. Unknown or duplicate identities, missing files and FFmpeg decoding errors are rejected. `--allow-partial` permits absent scene records, not invalid submitted videos. Absent records remain in the expected cohort and the report.

New CLI language precedence: `--language` > submission row `language` > advanced `asr_language` setting > `auto`. Task language describes the generation requirement; it does not force the ASR language. Auto mode does not require a language hint; it does not translate the answer. Automatic recognition is the default; user-specified hints are optional.

## Results and aggregation

Top-level `scores.jsonl` contains one scene/repeat record with all original metric details and explicit `metric_statuses`; `summary.json` contains overall, domain and request summaries, coverage and missing/invalid records. `index.html` links to the unchanged detailed evaluator HTML in `evaluation/index.html`. `run_config.json` binds the dataset, submission, video hashes, language settings, effective evaluator configuration and metric protocol. The nested engine also preserves actual model asset hashes, runtime MediaPipe version, raw replies and immutable attempts. `run_status.json` distinguishes validation failure, running, failed and complete-with-gaps states.

Aggregation remains **repeat → scene → question/request → source**, equally weighted at each level. Domains are computed by applying this same routine to each domain's original sources. Thus three finance scenes do not become three independent requests. Requests sharing a financial report still share its source weight, matching the existing paper exporter. Numeric full-cohort values and observed partial means remain distinct. N/A, unknown, skipped, failed and missing-input records are not assigned zero; request execution completion is separate from metric observation completeness. For Jerk, partial `observed_value` never becomes the full-video value.

Failed API requests in content/visual windows mark the outer stage retryable. `--resume` keeps completed stages, raw replies and prior attempts, but retries the failed stage in a new attempt. Changing task/oracle data, videos, settings, code or model assets requires a new run directory. A corrected incomplete submission is a changed cohort and also uses a new directory.

