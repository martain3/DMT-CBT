#!/usr/bin/env python3
import argparse
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import torch


STRATEGY_META_KEYS = {
    "completion_override",
    "extraction_repaired",
    "extraction_fallback",
}
DEFAULT_SIMILARITY_MODEL_PATH = "models/embedding/"
_SIMILARITY_BACKEND = None


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return " ".join(str(value).strip().split())


def char_ngram_counter(text: str, min_n: int = 2, max_n: int = 4):
    text = normalize_text(text)
    if not text:
        return Counter()
    feats = Counter()
    for n in range(min_n, max_n + 1):
        if len(text) < n:
            continue
        for i in range(len(text) - n + 1):
            feats[text[i : i + n]] += 1
    if not feats:
        feats[text] += 1
    return feats


def cosine_from_counters(a: Counter, b: Counter):
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def text_cosine(a, b):
    return cosine_from_counters(char_ngram_counter(a), char_ngram_counter(b))


@lru_cache(maxsize=2)
def _load_similarity_model(model_path: str):
    from transformers import AutoModel, AutoTokenizer

    resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True)
    model = model.to(resolved_device)
    model.eval()
    return tokenizer, model, resolved_device


def _mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def embedding_cosine(a, b, model_path=DEFAULT_SIMILARITY_MODEL_PATH):
    global _SIMILARITY_BACKEND
    norm_a = normalize_text(a)
    norm_b = normalize_text(b)
    if not norm_a and not norm_b:
        if _SIMILARITY_BACKEND is None:
            _SIMILARITY_BACKEND = "bge-large-zh-v1.5"
        return 1.0
    if not norm_a or not norm_b:
        if _SIMILARITY_BACKEND is None:
            _SIMILARITY_BACKEND = "bge-large-zh-v1.5"
        return 0.0
    try:
        tokenizer, model, resolved_device = _load_similarity_model(str(model_path))
        with torch.no_grad():
            encoded = tokenizer(
                [norm_a, norm_b],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            encoded = {k: v.to(resolved_device) for k, v in encoded.items()}
            outputs = model(**encoded)
            embeddings = _mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            score = torch.matmul(embeddings[0], embeddings[1]).item()
        _SIMILARITY_BACKEND = "bge-large-zh-v1.5"
        return float(score)
    except Exception as exc:
        if _SIMILARITY_BACKEND is None or _SIMILARITY_BACKEND == "bge-large-zh-v1.5":
            _SIMILARITY_BACKEND = f"char_ngram_cosine_fallback({type(exc).__name__})"
            print(
                f"[Offline Eval] BGE 相似度模型加载失败，回退 text_cosine: "
                f"path={model_path} error={type(exc).__name__}: {exc}"
            )
        return text_cosine(norm_a, norm_b)


def similarity_backend_name():
    return _SIMILARITY_BACKEND or "bge-large-zh-v1.5"


def safe_div(num, den):
    return num / den if den else None


def f1_from_pr(tp, fp, fn):
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    if precision is None or recall is None or precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def macro_f1(y_true, y_pred, labels):
    scores = []
    for label in labels:
        tp = fp = fn = 0
        for gold, pred in zip(y_true, y_pred):
            if gold == label and pred == label:
                tp += 1
            elif gold != label and pred == label:
                fp += 1
            elif gold == label and pred != label:
                fn += 1
        scores.append(f1_from_pr(tp, fp, fn))
    return sum(scores) / len(scores) if scores else 0.0


def align_rows(gold_rows, pred_rows):
    pred_map = {}
    for row in pred_rows:
        key = (
            row.get("session_num"),
            row.get("turn_num"),
            row.get("stage_index_1based"),
            row.get("stage_turn_round"),
        )
        pred_map[key] = row

    pairs = []
    missing = []
    for row in gold_rows:
        key = (
            row.get("session_num"),
            row.get("turn_num"),
            row.get("stage_index_1based"),
            row.get("stage_turn_round"),
        )
        pred = pred_map.get(key)
        if pred is None:
            missing.append(key)
            continue
        pairs.append((row, pred))
    return pairs, missing


def get_strategy_payload(raw):
    raw = raw or {}
    return {k: v for k, v in raw.items() if k not in STRATEGY_META_KEYS}


def get_strategy_extractions(raw):
    raw = get_strategy_payload(raw)
    return {k: v for k, v in raw.items() if k != "is_completed"}


def extract_homework_text(row_like):
    for key in ("next_reference_homework", "reference_homework"):
        value = normalize_text(row_like.get(key, ""))
        if value:
            return value
    return ""


def metric_strategy(pairs, similarity_model_path=DEFAULT_SIMILARITY_MODEL_PATH):
    completion_total = 0
    completion_correct = 0
    tp = fp = fn = 0
    value_cosines = []
    rows = []

    for gold, pred in pairs:
        gold_strategy = get_strategy_payload((gold.get("strategy") or {}).get("parsed", {}))
        pred_strategy = get_strategy_payload(pred.get("strategy", {}))

        gold_completed = bool(gold_strategy.get("is_completed"))
        pred_completed = bool(pred_strategy.get("is_completed"))
        completion_total += 1
        completion_correct += int(gold_completed == pred_completed)

        gold_extractions = get_strategy_extractions(gold_strategy)
        pred_extractions = get_strategy_extractions(pred_strategy)
        keys = set(gold_extractions) | set(pred_extractions)

        per_row_tp = per_row_fp = per_row_fn = 0
        for key in keys:
            gv = normalize_text(gold_extractions.get(key, ""))
            pv = normalize_text(pred_extractions.get(key, ""))
            if key in gold_extractions and key in pred_extractions and gv == pv:
                tp += 1
                per_row_tp += 1
                value_cosines.append(1.0)
            else:
                if key in pred_extractions:
                    fp += 1
                    per_row_fp += 1
                if key in gold_extractions:
                    fn += 1
                    per_row_fn += 1
                if key in gold_extractions and key in pred_extractions:
                    value_cosines.append(embedding_cosine(gv, pv, similarity_model_path))

        rows.append(
            {
                "session_num": gold["session_num"],
                "turn_num": gold["turn_num"],
                "stage_name": gold["stage_name"],
                "gold_is_completed": gold_completed,
                "pred_is_completed": pred_completed,
                "gold_extractions": gold_extractions,
                "pred_extractions": pred_extractions,
                "row_tp": per_row_tp,
                "row_fp": per_row_fp,
                "row_fn": per_row_fn,
            }
        )

    return {
        "accuracy": safe_div(completion_correct, completion_total),
        "f1": f1_from_pr(tp, fp, fn),
        "value_cosine_mean": safe_div(sum(value_cosines), len(value_cosines)),
        "rows": rows,
    }


def metric_tool(pairs):
    gold_actions = []
    pred_actions = []
    tool_id_correct = 0
    tool_id_total = 0
    rows = []

    for gold, pred in pairs:
        gold_tool = (gold.get("tool") or {}).get("parsed", {})
        pred_tool = pred.get("tool_decision", {})
        gold_action = normalize_text(gold_tool.get("tool_action", "none")) or "none"
        pred_action = normalize_text(pred_tool.get("tool_action", "none")) or "none"
        gold_id = normalize_text(gold_tool.get("tool", "null")) or "null"
        pred_id = normalize_text(pred_tool.get("tool", "null")) or "null"

        gold_actions.append(gold_action)
        pred_actions.append(pred_action)

        if gold_action == "trigger" and pred_action == "trigger":
            tool_id_total += 1
            tool_id_correct += int(gold_id == pred_id)

        rows.append(
            {
                "session_num": gold["session_num"],
                "turn_num": gold["turn_num"],
                "stage_name": gold["stage_name"],
                "gold_action": gold_action,
                "pred_action": pred_action,
                "gold_tool": gold_id,
                "pred_tool": pred_id,
                "candidates": pred.get("tool_candidates", []),
            }
        )

    acc = safe_div(
        sum(int(g == p) for g, p in zip(gold_actions, pred_actions)),
        len(gold_actions),
    )
    return {
        "3class_accuracy": acc,
        "macro_f1": macro_f1(gold_actions, pred_actions, ["trigger", "none", "over"]),
        "tool_id_accuracy": safe_div(tool_id_correct, tool_id_total),
        "top1_accuracy": safe_div(tool_id_correct, tool_id_total),
        "rows": rows,
    }


def metric_homework(pairs, similarity_model_path=DEFAULT_SIMILARITY_MODEL_PATH):
    values = []
    rows = []
    for gold, pred in pairs:
        gold_hw = gold.get("homework", {}) or {}
        pred_hw = {
            "reference_homework": pred.get("reference_homework", ""),
            "next_reference_homework": pred.get("next_reference_homework", ""),
        }
        gold_text = extract_homework_text(gold_hw)
        pred_text = extract_homework_text(pred_hw)

        if gold_text or pred_text:
            sim = embedding_cosine(gold_text, pred_text, similarity_model_path)
            values.append(sim)
            rows.append(
                {
                    "session_num": gold["session_num"],
                    "turn_num": gold["turn_num"],
                    "stage_name": gold["stage_name"],
                    "gold_homework": gold_text,
                    "pred_homework": pred_text,
                    "cosine": sim,
                }
            )

    return {
        "embedding_cosine_similarity": safe_div(sum(values), len(values)),
        "evaluated_rows": len(values),
        "rows": rows,
        "similarity_backend": similarity_backend_name(),
    }


def metric_final_state(
    style_id, client_id, sessions, train_base_root: Path, pred_dataset_root: Path,
    similarity_model_path=DEFAULT_SIMILARITY_MODEL_PATH,
):
    values = []
    rows = []
    for session_num in sessions:
        gold_path = train_base_root / str(style_id) / str(client_id) / f"session{session_num}.jsonl"
        pred_path = pred_dataset_root / str(style_id) / str(client_id) / f"session{session_num}.json"
        if not gold_path.exists() or not pred_path.exists():
            continue
        gold_rows = load_jsonl(gold_path)
        pred_data = load_json(pred_path)
        gold_state = gold_rows[-1].get("state_after", {}) if gold_rows else {}
        pred_state = pred_data.get("final_state_ccd", {}) or {}
        sim = embedding_cosine(gold_state, pred_state, similarity_model_path)
        values.append(sim)
        rows.append(
            {
                "session_num": session_num,
                "gold_state": gold_state,
                "pred_state": pred_state,
                "cosine": sim,
            }
        )
    return {
        "embedding_cosine_similarity": safe_div(sum(values), len(values)),
        "evaluated_sessions": len(values),
        "rows": rows,
        "similarity_backend": similarity_backend_name(),
    }


def build_session_breakdown(all_pairs):
    session_map = defaultdict(list)
    for gold, pred in all_pairs:
        session_map[gold["session_num"]].append((gold, pred))
    return session_map


def main():
    parser = argparse.ArgumentParser(description="Offline small-batch eval for CBT agents.")
    parser.add_argument("--style", type=int, required=True)
    parser.add_argument("--client", type=int, required=True)
    parser.add_argument("--sessions", type=int, nargs="+", required=True)
    parser.add_argument(
        "--train-base-root",
        default="data/DMTCorpus/eval/trajectories",
    )
    parser.add_argument(
        "--pred-process-root",
        default="runs/process",
    )
    parser.add_argument(
        "--pred-dataset-root",
        default="data/DMTCorpus/eval/dialogues",
    )
    parser.add_argument(
        "--output",
        default="runs/system/offline_small_eval.json",
    )
    args = parser.parse_args()

    train_base_root = Path(args.train_base_root)
    pred_process_root = Path(args.pred_process_root)
    pred_dataset_root = Path(args.pred_dataset_root)

    all_pairs = []
    missing_pred_rows = []

    for session_num in args.sessions:
        gold_path = train_base_root / str(args.style) / str(args.client) / f"session{session_num}.jsonl"
        pred_path = pred_process_root / str(args.style) / str(args.client) / f"session{session_num}.jsonl"
        if not gold_path.exists():
            raise FileNotFoundError(f"gold turn file 不存在: {gold_path}")
        if not pred_path.exists():
            raise FileNotFoundError(f"pred turn file 不存在: {pred_path}")

        gold_rows = load_jsonl(gold_path)
        pred_rows = load_jsonl(pred_path)
        pairs, missing = align_rows(gold_rows, pred_rows)
        all_pairs.extend(pairs)
        missing_pred_rows.extend(
            {
                "session_num": session_num,
                "key": list(key),
            }
            for key in missing
        )

    session_breakdown = build_session_breakdown(all_pairs)

    summary = {
        "config": {
            "style": args.style,
            "client": args.client,
            "sessions": args.sessions,
            "train_base_root": str(train_base_root),
            "pred_process_root": str(pred_process_root),
            "pred_dataset_root": str(pred_dataset_root),
        },
        "alignment": {
            "aligned_turns": len(all_pairs),
            "missing_pred_rows": missing_pred_rows,
        },
        "metrics": {
            "strategy_agent": metric_strategy(all_pairs),
            "tool": metric_tool(all_pairs),
            "homework_agent": metric_homework(all_pairs),
            "final_state_ccd": metric_final_state(
                args.style,
                args.client,
                args.sessions,
                train_base_root,
                pred_dataset_root,
            ),
        },
        "by_session": {},
    }

    for session_num, pairs in sorted(session_breakdown.items()):
        summary["by_session"][str(session_num)] = {
            "turns": len(pairs),
            "strategy_agent": {
                k: v for k, v in metric_strategy(pairs).items() if k != "rows"
            },
            "tool": {
                k: v for k, v in metric_tool(pairs).items() if k != "rows"
            },
            "homework_agent": {
                k: v for k, v in metric_homework(pairs).items() if k != "rows"
            },
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics = summary["metrics"]
    print("[System Eval] 完成")
    print(f"- output: {output_path}")
    print(f"- aligned_turns: {summary['alignment']['aligned_turns']}")
    print(
        "- strategy_agent:",
        json.dumps(
            {
                "accuracy": metrics["strategy_agent"]["accuracy"],
                "f1": metrics["strategy_agent"]["f1"],
            },
            ensure_ascii=False,
        ),
    )
    print(
        "- tool:",
        json.dumps(
            {
                "3class_accuracy": metrics["tool"]["3class_accuracy"],
                "macro_f1": metrics["tool"]["macro_f1"],
                "top1_accuracy": metrics["tool"]["top1_accuracy"],
            },
            ensure_ascii=False,
        ),
    )
    print(
        "- homework_agent:",
        json.dumps(
            {
                "embedding_cosine_similarity": metrics["homework_agent"]["embedding_cosine_similarity"],
                "evaluated_rows": metrics["homework_agent"]["evaluated_rows"],
                "backend": metrics["homework_agent"]["similarity_backend"],
            },
            ensure_ascii=False,
        ),
    )
    print(
        "- final_state_ccd:",
        json.dumps(
            {
                "embedding_cosine_similarity": metrics["final_state_ccd"]["embedding_cosine_similarity"],
                "evaluated_sessions": metrics["final_state_ccd"]["evaluated_sessions"],
                "backend": metrics["final_state_ccd"]["similarity_backend"],
            },
            ensure_ascii=False,
        ),
    )


if __name__ == "__main__":
    main()
