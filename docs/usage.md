# Advanced evaluation usage

## Export and directory layout

```bash
visualtalkbench tasks export --suite official-100 --output tasks/
visualtalkbench evaluate --suite official-100 --videos-dir outputs/my-agent --config config.yaml --output results/my-agent
```

Export writes one generation-only record per request to `tasks.jsonl` and a readable `tasks.md`. Asset objects contain `asset_id`, absolute `path` and `sha256`; scene objects contain `scene_id`, `ordinal` and `output_video`. The latter is relative to your chosen videos directory. No reference answers are exported. Paths reference the installed assets, so retain the dataset and re-export after moving it.

Directory submission uses exactly `<case_id>/<scene_id>.mp4`. The scanner accepts case-insensitive MP4 extensions, ignores non-MP4 files, and rejects unknown paths and duplicate scene videos. It scans one model/repeat; `--model-id` defaults to the directory basename. It saves the generated manifest in the result directory and uses the same validation and evaluation engine as manual submissions.

## Arbitrary filenames and repeats

Create `submissions/my-agent.jsonl` only when you need arbitrary filenames, multiple models or repeat IDs:

```jsonl
{"case_id":"cn_000002_1225067794/q02","scene_id":"scene-01","model_id":"my-agent","video":"../outputs/arbitrary first.mp4"}
{"case_id":"cn_000002_1225067794/q02","scene_id":"scene-02","model_id":"my-agent","video":"../outputs/part-B.mp4"}
{"case_id":"cn_000002_1225067794/q02","scene_id":"scene-03","model_id":"my-agent","video":"../outputs/final.mp4"}
```

This snippet covers only one request; add the other scenes for a complete run. Paths resolve relative to the JSONL file. Optional `repeat_id` is a positive integer, default 1; include every scene for each model and repeat. Do not supply questions or answers in submissions.

```bash
visualtalkbench evaluate --suite official-100 --submission submissions/my-agent.jsonl --config config.yaml --output results/my-agent
```

`--submission` and `--videos-dir` are mutually exclusive. `--model-id` applies only to directory submission.

## Partial runs, validation and resume

```bash
visualtalkbench evaluate --suite official-100 --videos-dir outputs/debug-agent --config config.yaml --output results/debug --allow-partial
visualtalkbench evaluate --suite official-100 --videos-dir outputs/debug-agent --config config.yaml --output results/debug --allow-partial --resume
```

Partial evaluation permits absent scenes, not corrupt or mismatched videos. Missing scenes remain in the expected cohort; partial observed means do not represent full-cohort results. Full evaluation requires 140 scenes per model/repeat.

Evaluation validates automatically. An optional standalone check for an existing manifest is:

```bash
visualtalkbench validate --suite official-100 --submission submissions/my-agent.jsonl
visualtalkbench dataset validate --suite official-100
```

An incomplete or invalid submission writes `submission_validation.json`, `summary.json` and `index.html` without scoring. Directory matching errors are reported before evaluation starts. Retry a corrected validation-only run with `--resume`, or use a new output. Once `run_config.json` exists, input/configuration changes require a new run directory. Unchanged retries retain previous attempts and retry failed stages.

## Languages, services and datasets

ASR defaults to automatic language recognition, independently of the task's output language. Use `--language zh` / `--language en`, or a submission row's `language`, to provide a hint. The CLI override has priority over a row's hint.

Use `--config config.yaml` to load model services, keys, local model paths and `runtime.workers`. If omitted, the CLI loads `config.yaml` in the working directory if present. `--workers` overrides `runtime.workers` for the current run. `--language` overrides ASR language per run; automatic recognition is the default. Relative model paths resolve against the config file. Use `config.yaml` for the shared model and runtime parameters.

Content, pointing and visual quality share the primary judge by default; define `content_judge` or `avatar_judge` in your config to use a different model for a stage. See [configuration](configuration.md) for fields and local checks.

`--dataset /path/to/official-100` selects a dataset copy. The wheel includes all official data. `dataset download --base-url URL` remains an optional mirror-repair command; it is unnecessary for the bundled dataset.
