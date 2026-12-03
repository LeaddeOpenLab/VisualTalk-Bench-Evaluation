# Inputs and outputs

Public manifests have `version: "visualbench_inputs_v1"`, a nonempty `videos` array, and optional `stages`. See [the bundled video example](../examples/README.md) and its [manifest](../examples/videos.json).

| Required video field | Meaning |
| --- | --- |
| `model_id` | Generator/model being evaluated |
| `source_id` | Source/task group for balanced aggregation |
| `question_id` | Question within the source |
| `question` | Question text |
| `standard_answer` | Supplied answer, identical across models for a question |
| `video` | Absolute path or path relative to the manifest |

Optional fields: `repeat_id` (positive integer, default 1), `scene_id` (nonempty string), `evidence` (same-video media evidence JSON). All required fields are nonempty strings. Visual quality uses reference-free v3.

The `stages` field selects which evaluations to run. Its default value includes `shared_content`, `pointing`, `avatar_quality` and `lip_sync`; any nonempty subset is supported. Preparation writes `standard_answers.json`, video-bound `references/*.json`, and `config.json` to a new directory.

## Configuration

The version is `visualbench_batch_v1`; explicit `sources` and `videos` replace dataset discovery. `fact_reference_kind` is `standard_answer`, and `cohort_scope` is `selected_videos`.

| Setting | Meaning |
| --- | --- |
| `content_judge` | `provider` (`local` for OpenAI-compatible or `gemini`), `name`, `base_url`, fact/observation concurrency |
| `judge`, `avatar_judge` | Pointing and visual models: `name`, `base_url`, `api_key_env` |
| `asr_model_path`, `asr_device`, `asr_language` | Timestamp alignment model/device and recognition language (`zh`/`en`) |
| `pointing.sampling_hz` | Default 5 fps |
| `lip_sync` | SyncNet `repo`, `device`, `mouth_python`, `face_model`, `vad_model`, scoring `rules` |
| `python`, `lip_sync_python` | Worker interpreters; install this package in each environment |
| `timeout_seconds` | Per-stage timeout, default 7200 |

Relative configuration paths resolve against the configuration file. Completed video rows require `video` and `fact_reference`. Advanced configurations may list missing/failed videos using `generation_status` (`missing`/`failed`) and `error`; these remain in comparison denominators. Only listed cases participate.

CLI `--workers` controls concurrent videos (1–8). Shared slots limit media/GPU/model work. Resume requires unchanged inputs, configuration, code and completed outputs; failed attempts remain inspectable.

## Outputs

- `index.html`: model summary, per-video metrics, coverage and evidence links.
- `results.json`, `summary.json`: full results and model aggregates.
- `scores.csv`, `model_scores.csv`: tabular values and coverage.
- `experiment.json`, `input_manifest.json`, `inputs/`: saved configuration, file hashes and sample records for each video.
- `videos/<id>/<stage>/state.json`, `attempt-*/worker.log`: status and failure details; successful attempts also contain observations, requests and reports.

Dry-run validates identities and video metadata without creating an evaluation run or calling models.
