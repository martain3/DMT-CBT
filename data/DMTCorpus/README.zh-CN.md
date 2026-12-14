# DMTCorpus 公开子集

[English](README.md) · **简体中文** · [返回首页](../../README.zh-CN.md)

`train/` 和 `eval/` 下的对话及轨迹均按 `<风格编号>/<病例编号>/session<N>` 组织。[项目首页](../../README.zh-CN.md)列出了六种交互风格及其编号。

- `dialogues/` 中的 JSON 数组保存咨询师和来访者发言。`assistant` 表示咨询师，`user` 表示来访者。可用时保留工具内容与非言语线索描述。
- `trajectories/` 中的 JSONL 每行保存一轮的治疗阶段、状态变化、各模块的输入输出、工具及作业决策。
- `eval/continuity/` 保存会谈结束时的跨会谈状态。
- `eval/multimodal/trajectories/` 保存多模态生成轨迹。
- `eval/rollouts/` 按方法存放生成对话。

## 使用说明

- 部分轨迹存在缺失。逐轮对齐时，请在[会谈清单](manifest.json)中筛选 `trajectory_status` 为 `complete` 的记录。
- `eval/rollouts/model_comparison/dmt_cbt_text/` 与 `eval/dialogues/` 包含相同的对话，合并时请勿重复计入。
- 部分开场白中的名称已匿名化。数据中不含 DISFA 原图。
