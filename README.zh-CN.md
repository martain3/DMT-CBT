# DMT-CBT

**面向 CBT 咨询的纵向治疗状态建模**

[English](README.md) · **简体中文**

DMT-CBT 是用于模拟多次认知行为治疗（CBT）会谈的研究框架。它在会谈中更新结构化治疗状态，将相关信息传递到后续会谈，并结合非言语线索、CBT 工具和家庭作业推进咨询。

[数据集](data/README.zh-CN.md) · [生成框架](framework/README.zh-CN.md) · [评估](evaluation/README.zh-CN.md) · [LoRA 权重](https://huggingface.co/martian3/DMT-CBT-LoRA)

## DMTCorpus

[公开子集](data/DMTCorpus/README.zh-CN.md)包含 30 个训练病例和 10 个评估病例，均覆盖下列六种交互风格。`dialogues/` 保存对话及非言语线索的文本描述，`trajectories/` 保存逐轮生成记录。

[配套资源](data/README.zh-CN.md)包括病例资料、认知概念化图（CCD）、家庭作业、CBT 工具和面部表情描述。DISFA 原图需单独申请授权。

## 六种来访者交互风格

| ID | 配置名称 | 英文说明 |
| ---: | --- | --- |
| 0 | 不被理解 | Feeling misunderstood |
| 1 | 被控制 | Feeling controlled |
| 2 | 防御或猜疑 | Defensive or suspicious behavior |
| 3 | 控制 | Controlling behavior |
| 4 | 顺从 | Passive compliance |
| 5 | 推卸责任 | Externalizing responsibility |

风格编号与 [原始风格描述](framework/config.yaml) 中 `style_list` 的顺序一致。

## LoRA 模型权重

五组适配器托管在 [Hugging Face](https://huggingface.co/martian3/DMT-CBT-LoRA)，仅供非商业学术研究使用。请先在模型页面申请访问。人工审批通过后，在仓库根目录运行以下命令。

```bash
python -m pip install -r framework/requirements-local.txt
hf auth login
hf download martian3/DMT-CBT-LoRA --local-dir models --include '*/adapter_config.json' '*/adapter_model.safetensors'
```

| 模块 | 本地适配器目录 | 基座模型 |
| --- | --- | --- |
| 文本咨询师 | `models/therapist/` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| 多模态咨询师 | `models/therapist_vl/` | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| 治疗状态跟踪与策略选择 | `models/strategy/` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| 工具选择 | `models/tool/` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| 家庭作业推荐 | `models/homework/` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |

基座模型需单独下载。默认将文本基座放在 `models/base/`，视觉语言基座放在 `models/vision/`。检索和相似度评估使用的 [BGE-large-zh-v1.5](https://huggingface.co/BAAI/bge-large-zh-v1.5) 放在 `models/embedding/`。如需更改路径，请修改[多模态生成配置](framework/multimodal/config.yaml)、[文本生成配置](framework/configs/local_agent.example.yaml)或[系统评估配置](evaluation/system/eval_spec.yaml)。

## 快速开始

在仓库根目录使用 Python 3.10 或更高版本。以下检查不调用模型。

```bash
python -m pip install -r requirements.txt
python scripts/verify_release.py
```

在本地设置 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL`。以下命令调用配置的模型生成会谈并导出对话。

```bash
python framework/interaction.py --config framework/config.yaml
python framework/build_datasets_compair_from_train_base.py
```

结果写入 `runs/`。参见[生成与过滤](framework/README.zh-CN.md)、[评估脚本与提示词](evaluation/README.zh-CN.md)和[专家评估协议](evaluation/expert/README.zh-CN.md)。

本项目用于模拟咨询研究。公开子集的评估结果仅反映受控模拟环境下的表现。
