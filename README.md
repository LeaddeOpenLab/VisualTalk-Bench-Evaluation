# VisualTalk-Bench

[Project page](https://leaddeopenlab.github.io/VisualTalk-Bench/) · [Paper](https://arxiv.org/abs/2611.25444) · [Website source](https://github.com/LeaddeOpenLab/VisualTalk-Bench)


[中文](README.zh-CN.md)

Install the evaluator, export the official tasks, generate videos with your own Agent, and evaluate them. Official-100 includes **100 requests, 140 scenes and 28 PDF/avatar assets**, already bundled in the repository, source release and wheel. No separate task download is needed.

## Demo video

https://github.com/user-attachments/assets/3697f659-1868-449d-b3f4-195e85a7e4dc

[Play in browser](https://leaddeopenlab.github.io/VisualTalk-Bench/assets/videos/reference/education_zh/edu_math_011_q01__scene-01.mp4) · [Bundled example and provenance](examples/README.md)

A selected reference scene from the project page is included for inspecting video format. For the current evaluation workflow, use the exported Official-100 tasks and the commands below.

## 1. Installation

Run these commands from the extracted source or repository root. Requires Linux, Python 3.10+ (tested with 3.11), and FFmpeg/ffprobe on PATH.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[media,asr,pose]'
ffmpeg -version
ffprobe -version
```

Configure API access and local models in section 5. For the offline test alone, `python -m pip install -e .` and FFmpeg/ffprobe suffice.

## 2. Quick Test

```bash
visualtalkbench smoke --output results/smoke
```

Open `results/smoke/results/index.html`. This creates synthetic videos and dispatches all evaluation stages in **mock mode**, with no API calls or model downloads. Successful output contains `pipeline_test: passed` and `model_scoring_performed: false`; model scores are null. **This is a software test, not a real evaluation.** Use a new output directory if rerunning smoke.

## 3. Prepare Tasks

```bash
visualtalkbench tasks export --suite official-100 --output tasks/
```

The command verifies the bundled dataset and writes:

- `tasks/tasks.md`: readable questions, language, scene order and count, asset paths, and expected video paths.
- `tasks/tasks.jsonl`: the same generation inputs in one record per request, ready for your Agent. Each scene has an `output_video` path.

The 100 requests comprise 20 finance requests with three scenes each, 40 Chinese education requests and 40 English education requests with one scene each. The export resolves the 16 PDF and 12 avatar assets to actual absolute paths on this machine. Keep the installed dataset in place; re-export on another machine. Export does not copy assets or include evaluation-only answers. Use a new export directory to avoid overwriting an existing export.

## 4. Prepare Videos

Give the exported questions and referenced assets to your own Agent. Generate one MP4 per scene, following each task's output language, scene count and order. Save videos under `outputs/my-agent/`, using each scene's `output_video` as the relative path:

```text
outputs/my-agent/
└── cn_000002_1225067794/
    └── q02/
        ├── scene-01.mp4
        ├── scene-02.mp4
        └── scene-03.mp4
```

This is the first finance request; follow the export for the other 99 requests. The slash in `case_id` represents a directory separator. A complete run needs **140 videos per model/repeat**. The directory workflow represents one model and one repeat; its model ID defaults to the directory name (`my-agent`), with optional `--model-id NAME`.

If your filenames are arbitrary, or you submit multiple models/repeats, use the existing [submission JSONL format](docs/usage.md#arbitrary-filenames-and-repeats). Writing a submission manually is optional.

## 5. Configure and Run Evaluation

For the first real evaluation, copy the configuration template:

```bash
cp config.example.yaml config.yaml
```

Open `config.yaml` and enter your service settings:

```yaml
asr:
  api_key: "YOUR_ASR_API_KEY"

judge:
  name: "YOUR_MULTIMODAL_MODEL_ID"
  base_url: "https://YOUR_PROVIDER/v1"
  api_key: "YOUR_JUDGE_API_KEY"
```

Set `api_key` to your service credential, `name` to your multimodal judge model, and `base_url` to the service API root. Adjust local model paths, language, device and concurrency in the same `config.yaml` if needed. Content, pointing and visual-quality stages use the same judge by default. The local configuration is excluded from source releases.

Download the two local models used during evaluation:

```bash
mkdir -p models
python -m pip install modelscope
python -c "from modelscope import snapshot_download; snapshot_download('iic/speech_timestamp_prediction-v1-16k-offline', local_dir='models/speech_timestamp_prediction-v1-16k-offline')"
curl -fL 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' -o models/pose_landmarker_lite.task
```

If the models are already installed, set `asr.model_path` and `pose.model_path` in `config.yaml` to their locations.

### First, try a real evaluation with one video

Start with a **single-scene education task**, such as `edu_math_001/q01` (see `tasks/tasks.jsonl` for the prompt and avatar asset). Generate a **spoken** MP4 answering that task with your own Agent, then place it at the exported output path:

```bash
mkdir -p outputs/trial-agent/edu_math_001/q01
cp /path/to/your-generated-video.mp4 outputs/trial-agent/edu_math_001/q01/scene-01.mp4

visualtalkbench evaluate \
  --suite official-100 \
  --videos-dir outputs/trial-agent \
  --output results/trial-agent \
  --config config.yaml \
  --allow-partial
```

This runs the **real ASR, judge and pose evaluation**, not the mock smoke test above. It requires the credentials and local models configured in this section. Open `results/trial-agent/index.html` and inspect `run_status.json` for failures. The other 139 scenes are marked missing, so **use this only to verify the real pipeline; do not treat its aggregate scores as a complete Official-100 result**. For another run, choose a new output directory, or use `--resume` if the inputs and settings are unchanged.

### Evaluate all scenes

With the 140 real scene videos prepared:

```bash
visualtalkbench evaluate \
  --suite official-100 \
  --videos-dir outputs/my-agent \
  --config config.yaml \
  --output results/my-agent
```

This reads `config.yaml`, scans videos, writes `results/my-agent/submission.jsonl`, validates the dataset and videos, then runs the existing five evaluation dimensions. No separate `validate` command is required. Unknown or duplicate MP4 paths are rejected rather than guessed. Missing scenes fail full evaluation; deliberate small trials can use `--allow-partial`, which retains missing scenes in the report.

## 6. Results

Open **`results/my-agent/index.html`** for the report and detailed evidence links.

| File | Contents |
| --- | --- |
| `summary.json` | Request, domain and overall summaries, with completion coverage |
| `scores.jsonl` | Per-scene/repeat metrics and statuses |
| `submission.jsonl` | Automatically matched videos, when using `--videos-dir` |
| `run_config.json` | Actual configuration and input/protocol identities |
| `evaluation/` | Detailed engine reports, CSV, raw replies and execution attempts |

Inspect completion coverage and failure statuses alongside scores; missing or not-applicable values are not zero. [Metric definitions](docs/metrics.md).

One `evaluate` command automatically retries failed stages up to 3 additional times, reusing completed stages. Configure `runtime.stage_retries` in `config.yaml` (0 disables automatic retries). The default waits are 5, 10 and 20 seconds; attempts and final failure status are recorded in `run_status.json`. Persistent failures still produce a nonzero exit code. No manual `--resume` is needed for these automatic retries.

To resume a process that was interrupted, or retry after the automatic retry limit is exhausted, keep the videos, configuration and output directory unchanged:

```bash
visualtalkbench evaluate \
  --suite official-100 \
  --videos-dir outputs/my-agent \
  --output results/my-agent \
  --config config.yaml \
  --resume
```

Keep any original `--model-id`, `--language`, `--config` and `--allow-partial` options too. Changed videos, added scenes, settings or protocol require a new output directory. Prior attempts are retained.

## 7. Additional Reference

The steps above are sufficient to run the benchmark. For detailed options:

- [Evaluation options and batch submissions](docs/usage.md)
- [Configuration parameters and model setup](docs/configuration.md)
- [Metric definitions and aggregation](docs/metrics.md)
- [Official-100 data and output formats](docs/data-format.md)

Code: [Apache-2.0](LICENSE). Source PDFs and avatar images retain their original rights.
