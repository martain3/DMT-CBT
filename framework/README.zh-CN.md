# 生成框架

[English](README.md) · **简体中文** · [返回项目首页](../README.zh-CN.md) · [模型下载与路径](../README.zh-CN.md#lora-模型权重)

在仓库根目录运行命令。API 设置读取 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL`，也可以写入本地配置，例如 `framework/config.local.yaml`。本地模型权重放在 `models/`，或在私有配置中指定位置。

| 入口 | 用途 |
| --- | --- |
| `interaction.py` | 生成 DMTCorpus 会谈及文本化非言语线索，记录状态更新、工具和作业 |
| `multimodal/interaction.py` | 使用本地 DISFA 图片库和模型适配器生成多模态会谈 |
| `batch_generate.py` | 按病例分批生成 |
| `build_datasets_compair_from_train_base.py` | 从逐轮轨迹导出对话格式 |
| `filter.py` | 依据会谈过滤规则处理生成结果，可读取 CTRS 评分 |
| `rewrite_dataset_surface.py` | 按 `rewrite.yaml` 配置进行可选的对话表层改写 |

运行文本生成和导出：

```bash
python framework/interaction.py --config framework/config.yaml
python framework/build_datasets_compair_from_train_base.py
```

输出保存在 `runs/`。运行多模态版本前安装 `framework/requirements-local.txt` 中的依赖，按 [DISFA 说明](../data/DISFA/README.zh-CN.md) 构建本地图像库，并设置模型权重和适配器。此版本中的来访者模拟器仍使用配置的 API。

## 病例与风格

`start_client_index` 和 `end_client_index` 指定病例列表的索引范围，从 0 开始，不含结束位置。输出文件名沿用原始病例 ID。

文本版通过 `hyperparameters.style` 选择一种风格，多模态版通过 `hyperparameters.style_ids` 选择多种风格。风格编号见[首页](../README.zh-CN.md)，提示词位于 `prompts/`。

生成后，若要按 CTRS 过滤，将 `evaluation/ctrs/ctrs_eval_config.yaml` 中的 `dataset_root` 设为 `runs/dialogues`，两个索引设为 `null`，并单独指定评分输出目录。完成六维评分后运行 `python framework/filter.py --ctrs-root runs/generated_ctrs`，其中 `runs/generated_ctrs` 应与评分输出目录一致。原始发布数据不会被覆盖。

本地向量模型放在 `models/embedding/`。要运行图像版，先准备 DISFA 与本地模型，再执行 `python framework/multimodal/interaction.py --config framework/multimodal/config.yaml`。将私有设置放入 `*.local.yaml`，通过 `--config` 指定。
