# VisualTalk-Bench

[Project page](https://leaddeopenlab.github.io/VisualTalk-Bench/) · [Paper](https://arxiv.org/abs/2611.25444) · [Website source](https://github.com/LeaddeOpenLab/VisualTalk-Bench)

[English](README.md)

**VisualTalk-Bench** 是由 Leadde AI 联合清华大学、中国科学技术大学提出的、面向用户问题驱动的 Avatar 视频讲解评测基准。它关注人物能否准确讲解信息，并在正确的时刻指向对应的视觉内容，覆盖金融报告讲解、中文教育和英文教育三类场景。

基准从**内容事实正确性、声画一致性、人物与内容的指向交互、视觉质量和运动平滑度**五个维度开展评测，分别报告七项指标。本仓库提供评测流程、Official-100 任务与素材、任务导出工具及附带证据的结果报告，便于研究者评测自己的模型或 Agent 生成的视频。

安装评测程序，导出官方任务，用自己的 Agent 生成视频，再执行评测。Official-100 包含 **100 道任务、140 个场景及 28 个 PDF/形象素材**，已随仓库、源码包和 wheel 提供，无需额外下载任务数据。

## 演示视频

https://github.com/user-attachments/assets/3697f659-1868-449d-b3f4-195e85a7e4dc

[在浏览器中播放](https://leaddeopenlab.github.io/VisualTalk-Bench/assets/videos/reference/education_zh/edu_math_011_q01__scene-01.mp4) · [仓库样例与来源](examples/README.md)

仓库保留了项目页中的一段参考场景视频，供查看成片格式。实际评测请使用下方导出的 Official-100 任务与新版命令。

## 1. 安装环境

在解压后的源码目录或仓库根目录执行。需要 Linux、Python 3.10+（已测试 3.11），以及 PATH 中可用的 FFmpeg/ffprobe。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[media,asr,pose]'
ffmpeg -version
ffprobe -version
```

API 和本地模型在第 5 节配置。只运行离线测试时，`python -m pip install -e .` 加 FFmpeg/ffprobe 即可。

## 2. 最小运行测试

```bash
visualtalkbench smoke --output results/smoke
```

打开 `results/smoke/results/index.html`。该命令生成合成视频，以 **mock 模式**调度全部评测阶段，不调用 API，也不下载模型。成功输出包含 `pipeline_test: passed` 和 `model_scoring_performed: false`，模型分数均为 null。**这只是软件流程测试，不是真实评测。** 再次运行 smoke 时请使用新的输出目录。

## 3. 获取生成任务

```bash
visualtalkbench tasks export --suite official-100 --output tasks/
```

命令校验随包提供的数据，并生成：

- `tasks/tasks.md`：便于阅读的问题、语言、场景顺序与数量、素材路径及视频保存路径。
- `tasks/tasks.jsonl`：相同生成输入的机器可读版本，每道任务一条，可直接交给自己的 Agent；每个场景包含 `output_video` 路径。

100 道任务包括 20 道财报题（每题 3 个场景）、40 道中文教育题和 40 道英文教育题（每题 1 个场景）。导出功能将 16 个 PDF 和 12 张形象图片解析为本机实际绝对路径。请保留已安装的数据目录；更换机器后重新导出。导出不会复制素材，也不包含仅供评测使用的标准答案。已有导出文件不会被覆盖，请使用新目录。

## 4. 准备视频

将导出的问题和对应素材交给自己的 Agent，遵循任务规定的语言、场景数量与顺序，每个场景生成一个 MP4。以每个场景的 `output_video` 为相对路径，保存在 `outputs/my-agent/` 下：

```text
outputs/my-agent/
└── cn_000002_1225067794/
    └── q02/
        ├── scene-01.mp4
        ├── scene-02.mp4
        └── scene-03.mp4
```

上例是第一道财报题，其余 99 道题按导出文件保存。`case_id` 中的斜杠对应目录层级。完整评测要求**每个模型、每次重复实验提供 140 个视频**。目录入口用于一个模型的一次实验，模型 ID 默认为目录名（`my-agent`），也可用 `--model-id NAME` 指定。

文件名没有规律，或要提交多个模型、重复实验时，继续使用[原有 submission JSONL 格式](docs/usage.md#arbitrary-filenames-and-repeats)。普通用户不必手写提交清单。

## 5. 配置并运行评测

首次真实评测时，复制配置模板：

```bash
cp config.example.yaml config.yaml
```

打开 `config.yaml`，把下面几项改成你自己的服务配置：

```yaml
asr:
  api_key: "YOUR_ASR_API_KEY"

judge:
  name: "YOUR_MULTIMODAL_MODEL_ID"
  base_url: "https://YOUR_PROVIDER/v1"
  api_key: "YOUR_JUDGE_API_KEY"
```

`api_key` 填对应服务的访问密钥，`name` 填视觉评测模型名，`base_url` 填服务的 API 根地址。其余参数（本地模型路径、自动识别语言、运行设备、并发数等）直接在同一个 `config.yaml` 里修改即可；默认三类视觉评测共用同一个 Judge。配置文件只保存在本地，不会随源码发布。

下载首次运行需要的两个本地模型：

```bash
mkdir -p models
python -m pip install modelscope
python -c "from modelscope import snapshot_download; snapshot_download('iic/speech_timestamp_prediction-v1-16k-offline', local_dir='models/speech_timestamp_prediction-v1-16k-offline')"
curl -fL 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' -o models/pose_landmarker_lite.task
```

已经下载过的模型无需重复下载，修改 `config.yaml` 中对应的 `asr.model_path`、`pose.model_path` 即可。

### 先用一个真实视频试跑

建议先从**单场景的教育任务**开始，例如 `edu_math_001/q01`（题目与数字人素材见 `tasks/tasks.jsonl`）。用自己的 Agent 生成一段**有口播**、回答该任务的 MP4，然后将它放在官方导出要求的位置：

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

这条命令会使用 `config.yaml` 中的服务和本地模型进行真实评分。查看 `results/trial-agent/index.html`，以及 `run_status.json` 中是否有评测失败。其余 139 个场景会被记为缺失，因此**只用来验证真实运行链路，不要把单视频的汇总分数当作完整 Official-100 结果**。再次运行请使用新输出目录，或在输入和配置不变时加 `--resume`。

### 批量评测全部场景

准备好 140 个真实场景视频后：

```bash
visualtalkbench evaluate \
  --suite official-100 \
  --videos-dir outputs/my-agent \
  --config config.yaml \
  --output results/my-agent
```

命令读取 `config.yaml`，扫描视频并生成 `results/my-agent/submission.jsonl`，自动校验数据和视频，再运行已有五项评测。无需预先单独执行 `validate`。无法匹配或重复的 MP4 路径会报错，不会猜测题号。缺失场景无法通过完整评测；有意进行小规模试跑时可加 `--allow-partial`，缺失场景仍会保留在报告中。

## 6. 查看结果

打开 **`results/my-agent/index.html`** 查看报告及详细证据链接。

| 文件 | 内容 |
| --- | --- |
| `summary.json` | 题目、领域及整体汇总，以及完成覆盖率 |
| `scores.jsonl` | 每个场景、重复实验的指标和状态 |
| `submission.jsonl` | 使用 `--videos-dir` 时自动匹配生成的提交清单 |
| `run_config.json` | 实际配置及输入、协议标识 |
| `evaluation/` | 详细评测报告、CSV、原始回复及执行记录 |

查看分数时同时查看完成覆盖率和失败状态；缺失或不适用的值不是零分。详见[指标定义](docs/metrics.md)。

一次 `evaluate` 命令会对失败阶段自动再试最多 3 次，成功阶段校验后复用，无需手动执行 `--resume`。可在 `config.yaml` 中设置 `runtime.stage_retries`（0 表示关闭自动重试）。默认依次等待 5、10、20 秒，各轮记录及最终状态保存在 `run_status.json`；次数耗尽仍有失败时，以非零退出码结束。

如果进程被中断，或自动重试次数耗尽后需要再次尝试，保持视频、配置与输出目录不变：

```bash
visualtalkbench evaluate \
  --suite official-100 \
  --videos-dir outputs/my-agent \
  --output results/my-agent \
  --config config.yaml \
  --resume
```

原先使用的 `--model-id`、`--language`、`--config` 和 `--allow-partial` 也应保留。更改视频、补充场景、变更配置或协议时需要使用新的输出目录。已有执行记录会保留。

## 7. 补充说明

按照上面的步骤即可完成评测，需要查看参数细节时再参考：

- [评测命令与批量提交](docs/usage.md)
- [配置参数与模型准备](docs/configuration.md)
- [评测指标与结果聚合](docs/metrics.md)
- [Official-100 数据与输出格式](docs/data-format.md)

代码采用 [Apache-2.0](LICENSE) 许可。原始 PDF 和形象图片保留各自权利。
