# Configuration

The main CLI uses `config.yaml` for model endpoints, API keys, local model paths and execution settings. Copy the editable example:

```bash
cp config.example.yaml config.yaml
```

The config file is YAML, relative paths are resolved from its directory, and `config.yaml` is excluded by `.gitignore` and the release manifest. Pass `--config /path/to/config.yaml` to select another file.

## Configuration fields

| Field | Meaning |
| --- | --- |
| `asr.api_key` | Access key for the evaluator's audio transcription service |
| `asr.model_path` | Local timestamp-alignment model directory |
| `asr.language` | `auto` (default), `zh`, or `en` |
| `asr.device` | Local alignment device, e.g. `cpu` |
| `judge.name` | Multimodal model identifier |
| `judge.base_url` | Judge API root (`.../v1` for OpenAI-compatible services) |
| `judge.api_key` | Judge API credential |
| `pose.model_path` | Local pose landmarker `.task` file |
| `runtime.workers` | Evaluation concurrency, 1–8 |
| `runtime.timeout_seconds` | Per-stage timeout |
| `runtime.stage_retries` | Automatic retries of failed stages within one `evaluate` command; non-negative integer, default 3; 0 disables |

By default, the content, pointing and visual-quality stages use the same `judge`. Optional `avatar_judge` and `content_judge` sections can set their own `name`, `base_url`, and `api_key`. `content_judge.provider` defaults to `local` (OpenAI-compatible API format). Configuration credentials are passed to isolated worker processes but excluded from `run_config.json` and reporting files. Store the settings used for a run in `config.yaml`; avoid putting credentials in shared copies of this file.

The main CLI treats `--workers` and `--language` as optional per-run overrides of the config. The sampling rates and score thresholds in `protocol.yaml` remain fixed by the official evaluation implementation.

Failed stages are automatically resumed after each evaluation round, up to `runtime.stage_retries` additional rounds. Completed stages are verified and reused, and each failed attempt is retained. The default waits are 5, 10 and 20 seconds (capped at 30 seconds for additional rounds). This is separate from the judge client's request retries. Missing inputs and uncertain model judgments do not trigger stage retries. If failures remain after the limit, the command exits nonzero. `run_status.json` records the round history under `automatic_retries`; no second command is needed for automatic recovery. Input/configuration validation errors and an interrupted process are not automatically retried.

## Dependencies and local models

Linux with Python 3.10+ and FFmpeg/ffprobe on `PATH`. Install all scoring dependencies:

```bash
python -m pip install -e '.[media,asr,pose]'
```

Download the two local model assets as shown in the main README, or set their existing locations in `config.yaml`:

```yaml
asr:
  model_path: "models/speech_timestamp_prediction-v1-16k-offline"
pose:
  model_path: "models/pose_landmarker_lite.task"
```

The aligner directory contains `model.pt`, `config.yaml`, `tokens.json`, `seg_dict`, and `am.mvn`. A separate pose interpreter can be set with `pose.python`, but it must have this package and the pose dependencies installed.

Verify imports and local model files from the project directory:

```bash
ffmpeg -version
ffprobe -version
python -c "import numpy, PIL, cv2, scenedetect, funasr, torch, torchaudio, mediapipe; print('Imports OK')"
python -c "from presentation_bench.benchmark.runner import settings; from presentation_bench.common.assets import model_assets; model_assets(settings('config.yaml'), ['media', 'jerk']); print('Local model files OK')"
```

To test real scoring with only one user-generated video, follow the one-video example in the README and pass `--allow-partial`. Use a new output directory for a different video or configuration.
