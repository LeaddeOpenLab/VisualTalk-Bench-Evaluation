# Metrics

The evaluator reports the following seven metrics:

| Configuration key | Result | Implementation |
| --- | --- | --- |
| `shared_content` | `visual_fact_accuracy`, `speech_fact_accuracy` | `content/observation.py`, `content/facts.py` |
| `shared_content` | `speech_visual_alignment` | `content/observation.py`, `content/evaluate.py` |
| `pointing` | `pointing_accuracy_b`, `pointing_rate` | `pointing/evaluate.py`, `pointing/scoring.py`, `worker.py` |
| `avatar_quality` | `avatar_visual_quality` | `visual/evaluate.py`, `visual/protocol.py` |
| `lip_sync` | `lip_sync_quality` | `lip/scoring.py`, `lip/evaluate.py`, `lip/syncnet.py` |

**Fact correctness:** independently scores visible and spoken claims. The latest protocol `explanation_fact_correctness_v1` labels claims as supported, valid extension, incorrect, or uncertain. Score = `100 × (supported + valid_extension) / (supported + valid_extension + incorrect)`. Uncertain judgments and execution failures are reported separately with coverage. Correct explanations extending the standard answer are accepted.

**Speech–visual alignment:** the shared-content workflow samples at 2 fps with an actual tail frame and no whole-video frame cap. Timed ASR utterances receive 2/1/0 (aligned/partially aligned without a key contradiction/contradictory or unrelated). Score = `100 × sum(valid grades) / (2 × valid applicable utterances)`. Silent intervals are still inspected for visual facts. Unknown or failed observations retain coverage information.

**Pointing:** the active B branch evaluates observed indication toward the spoken target. Hit/near/miss receive the stored weights; unknown cases and non-pointing segments are reported separately. Accuracy is over known pointing judgments, with coverage and bounds. Pointing rate separately records whether applicable speech segments actually receive an indication. Pointing accuracy measures correctness; pointing rate measures indication frequency.

Default weights are hit = 1, near = 0.5, miss = 0. Accuracy = `100 × (hit + 0.5 × near) / (hit + near + miss)`. Pointing rate = `100 × (hit + near + miss) / (hit + near + miss + not_pointing)`. Unknown and not-applicable segments are excluded from these ratios and explicitly counted; a zero denominator gives no score.

**Visual quality:** the v3 visual protocol checks six defect categories, with presenter/chart/background scope checks and rules preventing duplicated penalties for the same defect. Sampling settings, observations and per-category counts are saved with the results. This metric evaluates visible rendering defects. All models use the same reference-free full-frame protocol.

At 2 fps, each 5-second window scores 100 for no observed defect, 75 for one minor category, 50 for two or more minor categories, 25 for one major category, and 0 for two or more major categories. Major defects take precedence. Repeated instances of the same category count once. Fully unassessable windows have no score; video scores weight assessable windows by duration and retain missing-duration bounds.

**Lip synchronization:** combines native-timeline SyncNet features, VAD speech regions, and MediaPipe mouth motion. The score is a confirmed-pass duration lower bound over speech; silence earns no credit, and unassessable speech is retained in bounds/coverage. The default thresholds are the parameters used by the VisualBench evaluation protocol; they are recorded alongside each result for reproducibility.

Default 5-second windows require at least 0.6 seconds of observed speech, SyncNet confidence ≥ 3, zero-offset distance ≤ 12, absolute offset ≤ 120 ms, and confirmed frozen-mouth fraction ≤ 0.2 (mouth-range threshold 0.005). SyncNet measurements remain valid when auxiliary mouth landmarks are unavailable. Score = `100 × confirmed_pass_speech_seconds / total_speech_seconds`; no speech scores 0. Full rules and their hash are saved with each result.

Batch reporting validates protocol compatibility and balances repeats, scenes, questions and sources. Every metric uses a 0–100 scale. Failed and unknown judgments are recorded with their status and coverage. Reports distinguish full-cohort values from observed partial means and show coverage, bounds and execution failures. Pointing accuracy specifically reports known segments, with unknown rate separate; pointing rate describes frequency rather than quality.
