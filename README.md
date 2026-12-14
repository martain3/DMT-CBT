# DMT-CBT

**Longitudinal Therapeutic State Modeling for CBT Counseling**

**English** · [简体中文](README.zh-CN.md)

DMT-CBT is a research framework for simulating multi-session cognitive behavioral therapy (CBT). It tracks structured therapeutic states during a session, carries relevant information into later sessions, and uses nonverbal cues, CBT tools, and homework to support the interaction.

[Dataset](data/README.md) · [Framework](framework/README.md) · [Evaluation](evaluation/README.md) · [LoRA weights](https://huggingface.co/martian3/DMT-CBT-LoRA)

## DMTCorpus

The [public subset](data/DMTCorpus/README.md) includes 30 training cases and 10 evaluation cases, each covering the six interaction styles below. `dialogues/` contains conversations with text descriptions of nonverbal cues. `trajectories/` contains turn-by-turn generation records.

[Resources](data/README.md) include case profiles, cognitive conceptualization diagrams (CCDs), homework activities, CBT tools and facial expression descriptions. Access to DISFA images requires separate authorization.

## Client interaction styles

| ID | Original label | Description |
| ---: | --- | --- |
| 0 | 不被理解 | Feeling misunderstood |
| 1 | 被控制 | Feeling controlled |
| 2 | 防御或猜疑 | Defensive or suspicious behavior |
| 3 | 控制 | Controlling behavior |
| 4 | 顺从 | Passive compliance |
| 5 | 推卸责任 | Externalizing responsibility |

IDs follow the original `style_list` in the [generation configuration](framework/config.yaml).

## LoRA adapters

The five adapters are available on [Hugging Face](https://huggingface.co/martian3/DMT-CBT-LoRA) for non-commercial academic research. Request access on the model page. After manual approval, run these commands from the repository root.

```bash
python -m pip install -r framework/requirements-local.txt
hf auth login
hf download martian3/DMT-CBT-LoRA --local-dir models --include '*/adapter_config.json' '*/adapter_model.safetensors'
```

| Module | Local adapter directory | Base model |
| --- | --- | --- |
| Text therapist | `models/therapist/` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| Multimodal therapist | `models/therapist_vl/` | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| State tracking and strategy selection | `models/strategy/` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| Tool selection | `models/tool/` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| Homework recommendation | `models/homework/` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |

Download the base models separately. Place the text model in `models/base/` and the vision-language model in `models/vision/`. For retrieval and similarity scoring, place [BGE-large-zh-v1.5](https://huggingface.co/BAAI/bge-large-zh-v1.5) in `models/embedding/`. To use other paths, edit the [multimodal](framework/multimodal/config.yaml), [text agent](framework/configs/local_agent.example.yaml) or [system evaluation](evaluation/system/eval_spec.yaml) configuration.

## Quick start

Use Python 3.10 or later from the repository root. The verification step runs offline.

```bash
python -m pip install -r requirements.txt
python scripts/verify_release.py
```

Set `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `OPENAI_MODEL` locally. The following commands call the configured model to generate sessions and export the dialogues.

```bash
python framework/interaction.py --config framework/config.yaml
python framework/build_datasets_compair_from_train_base.py
```

Outputs go to `runs/`. See [generation and filtering](framework/README.md), [evaluation scripts and prompts](evaluation/README.md), and the [expert protocol](evaluation/expert/README.md).

DMT-CBT is a research framework. Results on this subset describe behavior in controlled simulations.
