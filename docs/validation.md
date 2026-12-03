# Software verification

Checks run on Linux with Python 3.11. The suite covers video processing, scoring and reporting for the seven VisualBench metrics.

| Check | Evidence |
| --- | --- |
| Regression tests | 301 passing tests for input binding, media extraction, fact correctness, alignment, pointing, visual quality, lip synchronization, aggregation and reports. |
| Protocol comparison | 27 deterministic cases preserve scores, coverage and bounds against the pre-reorganization implementation. The fact, pointing and visual-v3 judge prompts are preserved. |
| Original-source review | 101 shared core functions compared with the original research implementation: 83 match after import-path normalization; remaining changes were reviewed for current-protocol selection, runtime paths and reporting. 13 judge-prompt definitions match. |
| Independent installation | The wheel contains the 46 package modules. Both public commands work from a directory outside the source checkout. |
| Media and execution | FFmpeg video preparation, worker subprocess execution, resume-cache reuse, output-integrity checks and stage failure isolation. |
| Report generation | Pointing run/report/resume and visual-v3 run/report/revalidation with recorded test responses. |
| Source packaging | Python/JSON syntax, package imports and public file-set checks; the source archive contains a per-file SHA-256 manifest. |

Regression fixtures include generated videos, fixed model responses and numerical examples. The CI workflow runs the suite on Python 3.10–3.12. Runtime services, model assets and evaluation commands are documented in [runtime setup](runtime.md) and the [README](../README.md).
