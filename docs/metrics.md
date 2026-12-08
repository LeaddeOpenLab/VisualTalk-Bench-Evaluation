# Metrics

The evaluator groups its outputs into five evaluation dimensions. The following seven score fields are saved:

| Configuration key | Result | Implementation |
| --- | --- | --- |
| `shared_content` | `visual_fact_accuracy`, `speech_fact_accuracy` | `content/observation.py`, `content/facts.py` |
| `shared_content` | `speech_visual_alignment` | `content/observation.py`, `content/evaluate.py` |
| `pointing` | `pointing_accuracy_b`, `pointing_rate` | `pointing/evaluate.py`, `pointing/scoring.py`, `worker.py` |
| `avatar_quality` | `avatar_visual_quality` | `visual/evaluate.py`, `visual/protocol.py` |
| `jerk` | `jerk` | `motion/scoring.py`, `motion/evaluate.py`, `motion/pose.py` |

**Fact correctness:** independently scores visible and spoken claims. The latest protocol `explanation_fact_correctness_v1` labels claims as supported, valid extension, incorrect, or uncertain. Score = `100 × (supported + valid_extension) / (supported + valid_extension + incorrect)`. Uncertain judgments and execution failures are reported separately with coverage. Correct explanations extending the standard answer are accepted.

**Speech–visual alignment:** the shared-content workflow samples at 2 fps with an actual tail frame and no whole-video frame cap. Timed ASR utterances receive 2/1/0 (aligned/partially aligned without a key contradiction/contradictory or unrelated). Score = `100 × sum(valid grades) / (2 × valid applicable utterances)`. Silent intervals are still inspected for visual facts. Unknown or failed observations retain coverage information.

**Pointing:** the active B branch evaluates observed indication toward the spoken target. Hit/near/miss receive the stored weights; unknown cases and non-pointing segments are reported separately. Accuracy is over known pointing judgments, with coverage and bounds. Pointing rate separately records whether applicable speech segments actually receive an indication. Pointing accuracy measures correctness; pointing rate measures indication frequency.

Default weights are hit = 1, near = 0.5, miss = 0. Accuracy = `100 × (hit + 0.5 × near) / (hit + near + miss)`. Pointing rate = `100 × (hit + near + miss) / (hit + near + miss + not_pointing)`. Unknown and not-applicable segments are excluded from these ratios and explicitly counted; a zero denominator gives no score.

**Visual quality:** the v3 visual protocol checks six defect categories, with presenter/chart/background scope checks and rules preventing duplicated penalties for the same defect. Sampling settings, observations and per-category counts are saved with the results. This metric evaluates visible rendering defects. All models use the same reference-free full-frame protocol.

At 2 fps, each 5-second window scores 100 for no observed defect, 75 for one minor category, 50 for two or more minor categories, 25 for one major category, and 0 for two or more major categories. Major defects take precedence. Repeated instances of the same category count once. Fully unassessable windows have no score; video scores weight assessable windows by duration and retain missing-duration bounds.

**Jerk smoothness:** preserves the research implementation's `coverage_aware_jerk_v2` protocol. MediaPipe samples the shoulders, elbows and wrists (landmarks 11–16) at 15 fps by default. Coordinates are estimated image-space xyz; y is scaled by height/width so all axes use image-width units. Frames with any selected joint below visibility 0.5 are invalid.

For every consecutive four-frame window with all frames valid, compute `abs(p[t+3] - 3*p[t+2] + 3*p[t+1] - p[t]) * fps^3`. Jerk is the arithmetic mean over all valid windows, joints and xyz coordinates, in `image_width/s^3`; lower is smoother. This is the mean absolute coordinate derivative, not a Euclidean norm or a normalized 0–100 score.

Missing frames are never bridged. When any window is invalid, the full-video `value` is null and the local mean is retained as `details.observed_value`; `valid_windows`, `total_windows`, `window_coverage` and frame coverage are reported. No valid windows means no local value. Full-cohort aggregation uses only full-video values and checks fps, joints, coordinates, model hash and visibility threshold compatibility. Local values remain available in per-video JSON, CSV and HTML. A frozen pose also has zero Jerk; this measures smoothness, not motion naturalness.

Batch reporting validates protocol compatibility and balances repeats, scenes, questions and sources. The six content, pointing and visual metrics use a 0–100 scale; Jerk retains its original physical-coordinate units and lower-is-smoother direction. Failed and unknown judgments are recorded with their status and coverage. Reports distinguish full-cohort values from observed partial means and show coverage, bounds and execution failures. Pointing accuracy specifically reports known segments, with unknown rate separate; pointing rate describes frequency rather than quality.
