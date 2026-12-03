# VisualTalk-Bench 评测代码

**VisualTalk-Bench: Evaluating Question-Driven Avatar-Led Video Explanations** 配套评测代码。本仓库提供评测流程，不包含 Avatar-O 视频生成 Agent 或完整数据集。

[论文项目页](https://leaddeopenlab.github.io/VisualTalk-Bench/) · [论文](https://arxiv.org/abs/2611.25444) · [项目页源码](https://github.com/LeaddeOpenLab/VisualTalk-Bench) · [English](README.md)


输入成片视频、问题和标准答案，输出七项评测指标及对应的评测证据。

| 配置项              | 评测指标                  | 实现目录        |
| ---------------- | --------------------- | ----------- |
| `shared_content` | 画面事实正确率、语音事实正确率、声画一致性 | `content/`  |
| `pointing`       | 指向准确率、指示动作率           | `pointing/` |
| `avatar_quality` | 整帧视觉质量                | `visual/`   |
| `lip_sync`       | 口型同步质量                | `lip/`      |

先从画面和语音提取事实，再使用标准答案核验，并接受正确的补充解释。指向先定位语音所指对象，再判断动作。视觉质量使用无参考图 v3，分别检查人物、图表文字和背景。未知、未评估和执行失败保留覆盖率及原因。详见[指标规则](docs/metrics.md)。

## 自带测试样例

https://github.com/user-attachments/assets/3697f659-1868-449d-b3f4-195e85a7e4dc

[在浏览器中播放视频](https://leaddeopenlab.github.io/VisualTalk-Bench/assets/videos/reference/education_zh/edu_math_011_q01__scene-01.mp4)

仓库已包含论文项目页中的[中文数学讲解视频“乘法分配律”](examples/README.md)（约 20 秒），以及对应的示例问题和人工编写的标准答案。`examples/videos.json` 已指向该视频；安装后可直接执行下方准备及 `--dry-run` 命令，无需调用模型服务。计算完整指标仍需配置运行依赖、模型服务和资源。这是流程测试样例，不是正式 benchmark 问答或已发布分数。

## 安装与运行

Linux、Python 3.10+，系统需要 `ffmpeg`、`ffprobe`；Vertex 传输还需要 `curl`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[media,asr,lip-sync]'
```

按[运行环境](docs/runtime.md)准备服务、密钥及模型权重。修改 [examples/videos.json](examples/videos.json)，填写模型名、问题、标准答案及视频路径。相对路径以清单所在目录为基准；同一问题在不同模型间使用相同标准答案。

```bash
visualbench-prepare examples/videos.json --output results/inputs \
  --judge-model YOUR_MODEL --judge-base-url http://127.0.0.1:8008/v1
visualbench-evaluate --config results/inputs/config.json --output results/evaluation --dry-run
visualbench-evaluate --config results/inputs/config.json --output results/evaluation --workers 1
visualbench-evaluate --output results/evaluation --resume
```

准备命令设置事实正确性与声画一致性使用的评测模型；指向和视觉质量使用的模型分别在生成配置的 `judge`、`avatar_judge` 中设置。`python -m presentation_bench` 与 `visualbench-evaluate` 等价。需要部分指标时，在清单的 `stages` 中填写上表对应的配置项。

`--dry-run` 执行视频元数据、视频与标准答案的对应关系及文件哈希检查；去掉该选项后执行完整评测。续跑要求代码、配置和输入不变，已完成的评测结果会复用，失败的任务保留记录并重新执行。

打开 `results/evaluation/index.html` 查看结果。目录内同时生成 `results.json`、`summary.json`、`scores.csv`、`model_scores.csv`，每项评测保存模型回复、评分依据和运行日志。每项指标单独展示，不合成总分；按重复、场景、问题、来源依次等权汇总。

## 阅读代码与验证

从 [batch.py](presentation_bench/batch.py) 的 `run` 和 [worker.py](presentation_bench/worker.py) 的 `run` 开始，后者调用 `content/`、`pointing/`、`visual/` 和 `lip/` 中的 `evaluate.py`。

- [代码说明](docs/code-map.md)：每一步的输入、处理和证据。
- [输入格式](docs/inputs.md)：清单、配置及结果字段。
- [验证记录](docs/validation.md)：回归测试、原实现对照和独立安装检查。

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python scripts/check_release.py
```

测试用于检查评分计算、视频处理和报告生成，结果见[验证记录](docs/validation.md)。

## 许可证

本项目采用 [Apache License 2.0](LICENSE)。SyncNet 补丁保留[原项目的许可证声明](patches/SYNCNET_LICENSE.md)。
