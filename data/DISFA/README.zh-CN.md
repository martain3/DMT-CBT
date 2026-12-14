# DISFA 表情文本库

[English](README.md) · **简体中文** · [数据资源](../README.zh-CN.md)

`expression_descriptions.jsonl` 保存了本项目最终整理的 **1,029 条不同的表情文本描述**。每条包含文本编号、情绪标签、线索描述和结构化面部动作。文本已与受试者编号、图片和视频帧号分离，可以独立使用。

如需在本地构建图片库，请按 DISFA 官方流程 申请原始视频和 AU 标签，并遵守 数据使用协议。把下载的目录分别放到 `data/DISFA/local/Videos_LeftCamera/` 和 `data/DISFA/local/ActionUnit_Labels/`，再从仓库根目录运行：

```bash
python framework/pic_construct.py all
```

图片、元数据和索引写入 `runs/disfa/`。可通过 `--subjects` 指定使用范围。`--with-profiles` 为可选步骤，需要安装 DeepFace，生成仅供本地图片匹配使用的估计资料。
