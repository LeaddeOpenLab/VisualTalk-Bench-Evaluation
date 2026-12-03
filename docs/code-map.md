# Current evaluation flow

| Step | Code | Processing and saved evidence |
| --- | --- | --- |
| Prepare inputs | `inputs.prepare` | Validate video manifest; save questions, answers and the reference used by each video; write configuration. |
| Save run configuration | `batch.prepare`, `batch.run` | Probe videos; hash inputs and all package modules; save `experiment.json` and per-video samples. |
| Schedule | `batch.evaluate_video`, `execution.execute_step` | Manage concurrent tasks; run each evaluation in a separate process; retain execution logs and output file hashes. |
| Media | `worker.prepare_media`, `common/media.py`, `common/asr.py` | Decode full-video frames at 10 fps plus tail; extract audio; Qwen-ASR recognition and local timestamp alignment; verify evidence hashes. |
| Content | `content/evaluate.py`, `observation.py`, `facts.py` | Select 2 fps plus tail; observe timed speech and silent frames without the answer; deduplicate claims per modality; review correctness against the standard answer. Save units, observations, fact reviews, model requests and HTML. |
| Pointing | `pointing/evaluate.py` | Segment/refine speech (`speech.py`, `refine.py`); sample at 5 fps; establish page identity (`scenes.py`, `identity.py`); ground visible body targets (`grounding.py`, `binding.py`); evaluate pointing (`scoring.py`). Save speech plans, target boxes, judgments and a portable video/evidence report. |
| Visual quality | `visual/evaluate.py`, `protocol.py` | Native-size frames at 2 fps, 5-second windows, v3 inspections of presenter/charts/background, six defect categories. Save frames, replies, observations and HTML. |
| Lip synchronization | `lip/evaluate.py`, `syncnet.py`, `scoring.py` | Native-timeline SyncNet, ONNX VAD and MediaPipe mouth motion; speech-window scores and bounds. `cache.py` reuses hashed features; `mouth.py` runs in the configured landmark interpreter. |
| Reporting | `reporting.py`, `common/aggregate.py` | Check compatible protocols; aggregate repeats/scenes/questions/sources; produce HTML/JSON/CSV with coverage and failures. |

Shared media is needed by content and pointing. Visual quality and lip synchronization can finish even if shared ASR fails. Each metric keeps its own failure state.

`worker.py` calls the implementations for content, pointing, visual quality and lip synchronization. `common/judge.py` handles transport and recorded requests; `common/contracts.py` supplies bounded JSON/schema retries. Prompts live with the metric they implement.

The public entry points accept `visualbench_inputs_v1` manifests and `visualbench_batch_v1` configurations for the evaluations listed above.
