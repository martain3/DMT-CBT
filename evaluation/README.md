# Evaluation

**English** · [简体中文](README.zh-CN.md) · [Model downloads and paths](../README.md#lora-adapters)

Run from the repository root. API-backed evaluators read `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `OPENAI_MODEL`.

## Evaluation commands

| Evaluation | Entry point |
| --- | --- |
| CTRS, six dimensions | `python evaluation/ctrs/eval_py.py` |
| WAI | `python evaluation/wai/wai_eval.py` |
| Sequential PANAS | `python evaluation/panas/panas_eval.py` |
| Independent PANAS | `python evaluation/panas/panas_eval.py --config evaluation/panas/panas_eval_config_independent.yaml` |
| System components | `python evaluation/system/run_lora_eval_batch.py` |
| Memory response generation and scoring | `python evaluation/memory/eval_cross_session_memory_response_full.py` |
| Raw-dialogue retrieval | `python evaluation/memory/eval_raw_dialogue_retrieval.py --out-dir runs/raw_retrieval` |
| Verbal–nonverbal incongruence | `python evaluation/incongruence/run_eval.py --build-only`, then the appropriate scoring script |
| Automated pairwise preferences | `python evaluation/pairwise/compair.py` |

## Inputs and prompts

CTRS, WAI and PANAS read `data/DMTCorpus/eval/dialogues` by default. Set `dataset_root` and `output_dir` in the configuration to change the input and output directories. For paired comparisons, match case IDs, styles and session numbers.

- The six `ctrs/ctrs_eval_*.py` dimension scripts contain the CTRS prompts. WAI uses `wai/prompt.yaml`. Sequential and independent PANAS use `panas/prompt.yaml` and `panas/prompt_independent.yaml`, respectively.
- `pairwise/compair.py` and the [expert protocol](expert/README.md) share [four criteria](expert/rubric.zh-CN.md) covering helpfulness, empathy, logical coherence and guidance.
- Run `--build-only` to prepare samples offline, then `python evaluation/incongruence/run_eval.py --normalize-zh-only` followed by `judge_original.py` or `judge_cue_focused.py`. MESC adapters in `external/` read local inputs from `runs/external/`.

## Memory and statistics

These offline commands prepare samples and check prompt assembly and output formatting. Exclude the placeholder ratings produced by `--dry-run` from analyses.

```bash
python evaluation/memory/eval_cross_session_memory.py --build-only
python evaluation/incongruence/run_eval.py --build-only
python evaluation/memory/eval_cross_session_memory_response_full.py --dry-run --limit 1 --out-dir runs/smoke
```

Replay and response generation require the dependencies in `framework/requirements-local.txt` and local weights configured in `evaluation/system/eval_spec.yaml` and `framework/configs/local_agent.example.yaml`. Place the BGE retriever in `models/embedding/`. Use `--retrieve-only` for retrieval without response generation. For all four conditions, run `python evaluation/system/eval_api_memory.py`, rebuild the memory samples, then add `--all-conditions` to the raw-dialogue retrieval command above. This comparison requires both memory records for each transition.

The following example aggregates paired differences by source case using local rating directories. Other `--metric` options are `wai` and `ablation`. Filtering analysis requires your own pre-filter ratings and `runs/quality_control/dropped_sessions_case_study.json`.

```bash
python evaluation/statistics/recompute_session_statistics.py --metric ctrs --full runs/ctrs --control runs/ctrs_mirror --out-dir runs/statistics
```
