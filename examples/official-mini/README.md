# Real-task example, synthetic-output smoke test

Three exact requests from the frozen Official-100 release: one finance request with three scenes, one Chinese education request and one English education request. The task and oracle text are not invented. Necessary original PDFs and avatar images are included so the smoke command needs no dataset download.

Run `visualtalkbench smoke --output results/smoke` from an installed checkout. It generates a one-second test-pattern MP4 with a sine wave, writes an example submission, schedules all four evaluator stages representing the five dimensions, and creates the normal reports with `mode: mock`. All model scores are null. This checks the pipeline, not factuality, pointing, ASR, quality or pose estimation. The synthetic video is not a valid answer to the tasks.

To evaluate real videos for these tasks, supply your own five scene videos and run `visualtalkbench evaluate --suite example --dataset examples/official-mini --submission YOUR_SUBMISSION.jsonl --output results/example`. This command performs real scoring and requires configured services and model weights.
