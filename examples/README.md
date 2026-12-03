# Bundled video example

https://github.com/user-attachments/assets/3697f659-1868-449d-b3f4-195e85a7e4dc

[Open video in browser](https://leaddeopenlab.github.io/VisualTalk-Bench/assets/videos/reference/education_zh/edu_math_011_q01__scene-01.mp4)

The included Chinese mathematics scene explains the distributive property. It is copied byte-for-byte from the [paper project page](https://leaddeopenlab.github.io/VisualTalk-Bench/#examples).

- Sample: `edu_math_011_q01`, scene `scene-01`
- Video: [edu_math_011_q01__scene-01.mp4](https://leaddeopenlab.github.io/VisualTalk-Bench/assets/videos/reference/education_zh/edu_math_011_q01__scene-01.mp4), 1280×720, approximately 19.9 seconds.
- [Manifest](videos.json): a demonstration question and manually written standard answer matching this scene, not an official benchmark question/answer release or a published score fixture.
- Original: https://leaddeopenlab.github.io/VisualTalk-Bench/assets/videos/reference/education_zh/edu_math_011_q01__scene-01.mp4
- SHA-256: `784e64fa4b4e6268fd647aaedfc86a6f9f4205235e10f04d375f2245bca57f76`

From the repository root, with the package installed and FFmpeg/ffprobe on PATH:

```bash
visualbench-prepare examples/videos.json --output results/demo-inputs \
  --judge-model YOUR_MODEL --judge-base-url http://127.0.0.1:8008/v1
visualbench-evaluate --config results/demo-inputs/config.json \
  --output results/demo-evaluation --dry-run
```

`YOUR_MODEL` and the URL are configuration placeholders. Preparation and dry-run do not call a model service or compute metric scores. Use a fresh output directory when repeating preparation. To compute all metrics, follow [runtime setup](../docs/runtime.md), configure the judge/ASR/SyncNet services and assets, then run without `--dry-run`.

This selected reference scene is an integration example, not a full dataset or multi-model comparison.
