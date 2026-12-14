# 评估与复现

[English](README.md) · **简体中文** · [返回项目首页](../README.zh-CN.md) · [模型下载与路径](../README.zh-CN.md#lora-模型权重)

在仓库根目录运行，使用 API 的脚本读取 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL`。

## 评估入口

| 评估 | 入口 |
| --- | --- |
| CTRS 六维评分 | `python evaluation/ctrs/eval_py.py` |
| WAI | `python evaluation/wai/wai_eval.py` |
| 连续 PANAS | `python evaluation/panas/panas_eval.py` |
| 独立 PANAS | `python evaluation/panas/panas_eval.py --config evaluation/panas/panas_eval_config_independent.yaml` |
| 系统组件 | `python evaluation/system/run_lora_eval_batch.py` |
| 跨会谈记忆 | `python evaluation/memory/eval_cross_session_memory_response_full.py` |
| 原始对话检索 | `python evaluation/memory/eval_raw_dialogue_retrieval.py --out-dir runs/raw_retrieval` |
| 言语–非言语不一致 | `python evaluation/incongruence/run_eval.py --build-only`，再运行对应评分脚本 |
| 自动两两评估 | `python evaluation/pairwise/compair.py` |

## 输入与提示词

CTRS、WAI 和 PANAS 默认读取 `data/DMTCorpus/eval/dialogues`。可在配置中通过 `dataset_root` 和 `output_dir` 指定输入和输出目录。成对比较时按病例、风格和会谈序号匹配。

- CTRS 的评分提示保留在 `ctrs/ctrs_eval_*.py` 六个维度脚本中。WAI 使用 `wai/prompt.yaml`。连续和独立 PANAS 分别使用 `panas/prompt.yaml` 与 `panas/prompt_independent.yaml`。
- `pairwise/compair.py` 和[专家协议](expert/README.zh-CN.md)采用[同一套四维标准](expert/rubric.zh-CN.md)，包括帮助性、共情、逻辑连贯性和指导性。
- 不一致诊断通过 `--build-only` 从原始会谈中离线提取候选并抽样。随后运行 `python evaluation/incongruence/run_eval.py --normalize-zh-only` 并选择 `judge_original.py` 或 `judge_cue_focused.py`。MESC 适配脚本在 `external/`，本地输入放在 `runs/external/`。

## 记忆与统计

以下命令离线构建样本并检查提示词和输出格式。`--dry-run` 生成的占位评分不能用于分析。

```bash
python evaluation/memory/eval_cross_session_memory.py --build-only
python evaluation/incongruence/run_eval.py --build-only
python evaluation/memory/eval_cross_session_memory_response_full.py --dry-run --limit 1 --out-dir runs/smoke
```

本地回放及记忆回复生成需安装 `framework/requirements-local.txt` 中的依赖，配置 `evaluation/system/eval_spec.yaml` 和 `framework/configs/local_agent.example.yaml`，并准备对应权重。将 BGE 检索模型放入 `models/embedding/`。只做原始对话检索时可附加 `--retrieve-only`。要比较全部四组，先运行 `python evaluation/system/eval_api_memory.py`，再重新构建相邻会谈样本，最后运行上表中的原始对话检索命令并附加 `--all-conditions`。四组对比只纳入具有两份记忆记录的样本。

以下示例使用本地评分文件，按原始病例汇总配对差值。`--metric` 也支持 `wai` 和 `ablation`。过滤分析需要自行提供过滤前的完整评分及 `runs/quality_control/dropped_sessions_case_study.json`。

```bash
python evaluation/statistics/recompute_session_statistics.py --metric ctrs --full runs/ctrs --control runs/ctrs_mirror --out-dir runs/statistics
```
