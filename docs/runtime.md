# Runtime setup

Linux / Python 3.10+. Install the dependencies needed for the metrics you use:

| Extra | Purpose |
| --- | --- |
| `media` | NumPy, Pillow, OpenCV, PySceneDetect |
| `asr` | FunASR timestamp alignment, PyTorch and torchaudio; recognition uses Qwen-ASR API |
| `lip-sync` | SyncNet adapter, ONNX VAD and MediaPipe mouth landmarks |
| `test` | Deterministic software regressions and synthetic media checks |

```bash
python -m pip install -e '.[media,asr,lip-sync]'
```

FFmpeg and ffprobe must be on PATH. Native Vertex requests use curl. Model services are configured by URL; their serving frameworks are not bundled.

## Assets

```text
models/
  speech_timestamp_prediction-v1-16k-offline/  # local FunASR timestamp predictor
  face_landmarker.task                        # mouth motion
  silero_vad.onnx                             # speech detection
third_party/
  syncnet/                                   # upstream source and weights
```

Apply the [SyncNet native-timeline patch](../patches/README.md) to the recorded upstream revision. Supply `data/syncnet_v2.model`, `detectors/s3fd/weights/sfd_face.pth`, and upstream dependencies in the interpreter used for lip-sync. The adapter records source/model hashes and always preserves the original audio/video timeline. Source archives contain no downloaded code or weights.

| Environment variable | Default |
| --- | --- |
| `VISUALBENCH_WORKSPACE` | Current working directory |
| `VISUALBENCH_MODELS` | `<workspace>/models` |
| `VISUALBENCH_CACHE` | `<workspace>/.cache/visualbench` |
| `VISUALBENCH_SYNCNET` | `<workspace>/third_party/syncnet` |
| `VISUALBENCH_MOUTH_PYTHON` | Current Python; MediaPipe mouth extraction |
| `VISUALBENCH_METRICS_PYTHON` | Current Python; SyncNet/VAD/scoring |

Set these before Python starts. Config paths `python`, `lip_sync_python`, `asr_model_path` and the `lip_sync` settings override defaults. If using multiple interpreters, install this package and the corresponding dependencies in each. Reports go to the selected `--output` directory.

## Services

Copy `.env.example` to `.env`, fill credentials, then explicitly export them:

```bash
set -a
source .env
set +a
```

- `DASHSCOPE_API_KEY`: Qwen-ASR actual audio recognition (`qwen3-asr-flash`); local FunASR provides sentence timestamps. `asr_language` is `zh` or `en`.
- `BENCH_JUDGE_API_KEY`, `BENCH_JUDGE_MODEL`, `BENCH_JUDGE_BASE_URL`: pointing defaults and OpenAI-compatible content transport. Loopback judges need no external credential.
- `ARK_API_KEY`, `ARK_MODEL`, `ARK_BASE_URL`: default visual-quality service. Configure a model available to your account or replace `avatar_judge` with your endpoint/model and `api_key_env`.
- `VERTEX_API_KEY`: native Gemini content transport. Prepare inputs with `--provider gemini --judge-model YOUR_MODEL --judge-base-url https://aiplatform.googleapis.com/v1`. Configure pointing and visual judges separately.

`content_judge.provider=local` means OpenAI-compatible transport and also supports remote endpoints. Native Gemini accepts an explicit `key_file` containing an API-key object; environment credentials take precedence. Credential files are restricted to the official Vertex HTTPS endpoint. No credential file is read implicitly.

Changing model, prompts, sampling or thresholds changes the evaluation protocol. Keep configuration snapshots, coverage and evidence alongside reported scores. Saved requests contain the evaluated media/text; they are runtime artifacts outside the source bundle.
