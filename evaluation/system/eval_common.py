#!/usr/bin/env python3
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import torch


STRATEGY_META_KEYS = {
    "completion_override",
    "extraction_repaired",
    "extraction_fallback",
}

HOMEWORK_PROMPT_PATH = Path("framework/prompts/homework.yaml")
DEFAULT_SIMILARITY_MODEL_PATH = "models/embedding/"
_SIMILARITY_BACKEND = None


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_yaml_like_json(path: Path):
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError("缺少 PyYAML，无法读取 eval_spec.yaml") from exc
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_homework_prompt_template():
    if not HOMEWORK_PROMPT_PATH.exists():
        return ""
    data = load_yaml_like_json(HOMEWORK_PROMPT_PATH) or {}
    if not isinstance(data, dict):
        return ""
    return str(data.get("homework_agent_prompt", "")).strip()


def resolve_similarity_model_path(spec=None):
    spec = spec or {}
    similarity_cfg = spec.get("similarity", {}) or {}
    model_path = similarity_cfg.get("model_path", DEFAULT_SIMILARITY_MODEL_PATH)
    return str(model_path or DEFAULT_SIMILARITY_MODEL_PATH)


def parse_json_safe(llm_output):
    if llm_output is None:
        return {}
    if not isinstance(llm_output, str):
        llm_output = str(llm_output)
    try:
        return json.loads(llm_output)
    except json.JSONDecodeError:
        pass
    cleaned = re.sub(r"<think>.*?</think>", "", llm_output, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned:
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
    json_match = re.search(r"```json(.*?)```", llm_output, re.DOTALL | re.IGNORECASE)
    if json_match:
        try:
            return json.loads(json_match.group(1).strip())
        except json.JSONDecodeError:
            pass
    starts = [m.start() for m in re.finditer(r"\{", llm_output)]
    for s in starts:
        depth = 0
        for i in range(s, len(llm_output)):
            ch = llm_output[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = llm_output[s : i + 1].strip()
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    return {}


def extract_res_text(raw_output: str) -> str:
    if not isinstance(raw_output, str):
        return ""
    m = re.search(r"<res>(.*?)</res>", raw_output, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return (m.group(1) or "").strip()
    return ""


def json_text(obj):
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(obj)


def fill_named_placeholders(template: str, values):
    rendered = str(template or "")
    for key, value in (values or {}).items():
        rendered = rendered.replace(f"{{{key}}}", str(value))
    return rendered


def format_homework_candidate(candidate):
    if not isinstance(candidate, dict):
        return ""
    return (
        f"- 活动类别：{candidate.get('ac_label', '未分类')}\n"
        f"  活动名称：{candidate.get('activity', '')}\n"
        f"  难度等级：{candidate.get('difficulty_label', '未标注')}"
    )


def format_homework_candidates_for_prompt(candidates):
    if not isinstance(candidates, list) or not candidates:
        return "无"
    blocks = []
    for idx, candidate in enumerate(candidates, start=1):
        block = format_homework_candidate(candidate)
        if block:
            blocks.append(f"候选作业{idx}：\n{block}")
    return "\n\n".join(blocks) if blocks else "无"


def build_homework_prompt_from_row(row):
    h = row.get("homework", {}) or {}
    next_candidates = h.get("next_candidates", [])
    prompt_template = load_homework_prompt_template()
    current_state_ccd = row.get("state_after") if isinstance(row.get("state_after"), dict) else {}
    prompt = fill_named_placeholders(
        prompt_template,
        {
            "current_state_ccd": json.dumps(current_state_ccd or {}, ensure_ascii=False),
            "candidate_homeworks": format_homework_candidates_for_prompt(next_candidates),
        },
    )
    if prompt:
        return prompt
    payload = {
        "target": "homework",
        "state_after": current_state_ccd,
        "reference_homework_before": h.get("reference_homework", ""),
        "next_reference_homework": h.get("next_reference_homework", ""),
        "next_candidates": next_candidates,
    }
    return json_text(payload)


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
                f"[System Eval] BGE 相似度模型加载失败，回退 text_cosine: "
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


def gather_pairs(style, client, sessions, train_base_root: Path, pred_process_root: Path):
    all_pairs = []
    missing_pred_rows = []
    for session_num in sessions:
        gold_path = train_base_root / str(style) / str(client) / f"session{session_num}.jsonl"
        pred_path = pred_process_root / str(style) / str(client) / f"session{session_num}.jsonl"
        if not gold_path.exists():
            raise FileNotFoundError(f"gold turn file 不存在: {gold_path}")
        if not pred_path.exists():
            raise FileNotFoundError(f"pred turn file 不存在: {pred_path}")
        gold_rows = load_jsonl(gold_path)
        pred_rows = load_jsonl(pred_path)
        pairs, missing = align_rows(gold_rows, pred_rows)
        all_pairs.extend(pairs)
        missing_pred_rows.extend(
            {"session_num": session_num, "key": list(key)} for key in missing
        )
    return all_pairs, missing_pred_rows


def gather_gold_rows(style, client, sessions, train_base_root: Path):
    rows = []
    resolved_client = resolve_client_id(style, client, sessions, train_base_root)

    for session_num in sessions:
        gold_path = train_base_root / str(style) / str(resolved_client) / f"session{session_num}.jsonl"
        if not gold_path.exists():
            raise FileNotFoundError(f"gold turn file 不存在: {gold_path}")
        rows.extend(load_jsonl(gold_path))
    return rows


def resolve_client_id(style, client, sessions, train_base_root: Path):
    # Archive paths use original source IDs, including gaps.
    return client


def excluded_sessions(root):
    if Path(root).resolve() != Path(__file__).resolve().parents[2] / "data/DMTCorpus/eval/trajectories":
        return set()
    data = load_json(Path(root).parents[1] / "manifest.json")
    return {(r["style_id"], r["case_id"], r["session"]) for r in data["splits"]["eval"]["sessions"]
            if r["trajectory_status"] != "complete"}


def build_session_breakdown(all_pairs):
    session_map = defaultdict(list)
    for gold, pred in all_pairs:
        session_map[gold["session_num"]].append((gold, pred))
    return session_map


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
    acc = safe_div(sum(int(g == p) for g, p in zip(gold_actions, pred_actions)), len(gold_actions))
    return {
        "3class_accuracy": acc,
        "macro_f1": macro_f1(gold_actions, pred_actions, ["trigger", "none", "over"]),
        "tool_id_accuracy": safe_div(tool_id_correct, tool_id_total),
        # 兼容旧字段；语义现在等同于“gold 和 pred 都为 trigger 时的 tool_id_accuracy”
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


def metric_therapist(pairs, similarity_model_path=DEFAULT_SIMILARITY_MODEL_PATH):
    values = []
    rows = []
    for gold, pred in pairs:
        gold_text = normalize_text((gold.get("therapist") or {}).get("text", ""))
        pred_text = normalize_text(pred.get("therapist_text", ""))
        if gold_text or pred_text:
            sim = embedding_cosine(gold_text, pred_text, similarity_model_path)
            values.append(sim)
            rows.append(
                {
                    "session_num": gold["session_num"],
                    "turn_num": gold["turn_num"],
                    "stage_name": gold["stage_name"],
                    "gold_therapist": gold_text,
                    "pred_therapist": pred_text,
                    "cosine": sim,
                }
            )
    return {
        "embedding_cosine_similarity": safe_div(sum(values), len(values)),
        "evaluated_rows": len(values),
        "rows": rows,
        "similarity_backend": similarity_backend_name(),
        "note": "当前是离线文本相似度检查，默认使用 BGE；仍不等同于专家评测。",
    }


def metric_final_state(
    style, client, sessions, train_base_root: Path, pred_dataset_root: Path,
    similarity_model_path=DEFAULT_SIMILARITY_MODEL_PATH,
):
    values = []
    rows = []
    for session_num in sessions:
        gold_path = train_base_root / str(style) / str(client) / f"session{session_num}.jsonl"
        pred_path = pred_dataset_root / str(style) / str(client) / f"session{session_num}.json"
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


def metric_final_state_from_generated(
    session_generated_rows, similarity_model_path=DEFAULT_SIMILARITY_MODEL_PATH
):
    values = []
    rows = []
    for session_num, generated_rows in sorted(session_generated_rows.items()):
        final_pred = {}
        final_gold = {}
        for item in generated_rows:
            pred_payload = item.get("pred_parsed") or {}
            gold_state = item.get("gold_state_after") or {}
            if item.get("pred_is_completed"):
                for key, value in pred_payload.items():
                    if key == "is_completed":
                        continue
                    if normalize_text(value):
                        final_pred[key] = value
            final_gold = gold_state
        sim = embedding_cosine(final_gold, final_pred, similarity_model_path)
        values.append(sim)
        rows.append(
            {
                "session_num": session_num,
                "gold_state": final_gold,
                "pred_state": final_pred,
                "cosine": sim,
            }
        )
    return {
        "embedding_cosine_similarity": safe_div(sum(values), len(values)),
        "evaluated_sessions": len(values),
        "rows": rows,
        "similarity_backend": similarity_backend_name(),
    }


def build_base_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--style", type=int, required=True)
    parser.add_argument("--client", type=int, required=True)
    parser.add_argument("--sessions", type=int, nargs="+", required=True)
    parser.add_argument("--train-base-root", default="data/DMTCorpus/eval/trajectories")
    parser.add_argument("--pred-process-root", default="runs/process")
    parser.add_argument("--pred-dataset-root", default="data/DMTCorpus/eval/dialogues")
    parser.add_argument("--spec", default="evaluation/system/eval_spec.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--save-generations", default=None)
    return parser


def make_output_dir(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def write_result(path: Path, payload):
    make_output_dir(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def common_context(args):
    spec = load_yaml_like_json(Path(args.spec))
    train_base_root = Path(args.train_base_root)
    pred_process_root = Path(args.pred_process_root)
    pred_dataset_root = Path(args.pred_dataset_root)
    pairs, missing = gather_pairs(
        args.style, args.client, args.sessions, train_base_root, pred_process_root
    )
    by_session = build_session_breakdown(pairs)
    return {
        "spec": spec,
        "pairs": pairs,
        "by_session": by_session,
        "missing_pred_rows": missing,
        "train_base_root": train_base_root,
        "pred_process_root": pred_process_root,
        "pred_dataset_root": pred_dataset_root,
    }


def common_gold_context(args):
    spec = load_yaml_like_json(Path(args.spec))
    train_base_root = Path(args.train_base_root)
    resolved_client = resolve_client_id(args.style, args.client, args.sessions, train_base_root)
    gold_rows = gather_gold_rows(args.style, args.client, args.sessions, train_base_root)
    by_session = defaultdict(list)
    for row in gold_rows:
        by_session[row["session_num"]].append(row)
    return {
        "spec": spec,
        "gold_rows": gold_rows,
        "by_session": by_session,
        "train_base_root": train_base_root,
        "requested_client": args.client,
        "resolved_client": resolved_client,
    }


class TextLoraGenerator:
    def __init__(self, base_model_path, lora_path, runtime_cfg):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.base_model_path = base_model_path
        self.lora_path = lora_path
        self.runtime_cfg = runtime_cfg or {}
        self.device = "cuda" if torch.cuda.is_available() and str(self.runtime_cfg.get("device", "cuda")) == "cuda" else "cpu"
        self.gpu_id = int(self.runtime_cfg.get("gpu_id", 0))

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs = {"torch_dtype": torch.float16 if self.device == "cuda" else torch.float32}
        if self.device == "cuda":
            model_kwargs["device_map"] = {"": self.gpu_id}
        self.base_model = AutoModelForCausalLM.from_pretrained(base_model_path, **model_kwargs)
        self.model = PeftModel.from_pretrained(self.base_model, lora_path)
        self.model.eval()

    def generate(self, prompt, max_new_tokens=256, temperature=0.0):
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")
        if self.device == "cuda":
            inputs = {k: v.to(f"cuda:{self.gpu_id}") for k, v in inputs.items()}
        else:
            inputs = {k: v.to("cpu") for k, v in inputs.items()}

        do_sample = float(temperature) > 0
        gen_kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


class MultiLoraTextGenerator:
    def __init__(self, base_model_path, adapter_paths, runtime_cfg):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not adapter_paths:
            raise ValueError("adapter_paths 不能为空")

        self.base_model_path = base_model_path
        self.adapter_paths = dict(adapter_paths)
        self.runtime_cfg = dict(runtime_cfg or {})
        self.device = (
            "cuda"
            if torch.cuda.is_available() and str(self.runtime_cfg.get("device", "cuda")) == "cuda"
            else "cpu"
        )
        self.gpu_id = int(self.runtime_cfg.get("gpu_id", 0))

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs = {
            "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
        }
        if self.device == "cuda":
            model_kwargs["device_map"] = {"": self.gpu_id}

        base_model = AutoModelForCausalLM.from_pretrained(base_model_path, **model_kwargs)

        names = list(self.adapter_paths.keys())
        first_name = names[0]
        first_path = self.adapter_paths[first_name]
        self.model = PeftModel.from_pretrained(base_model, first_path, adapter_name=first_name)
        for name in names[1:]:
            self.model.load_adapter(self.adapter_paths[name], adapter_name=name)
        self.model.eval()
        self.current_adapter = first_name

    def set_adapter(self, adapter_name):
        if adapter_name != self.current_adapter:
            self.model.set_adapter(adapter_name)
            self.current_adapter = adapter_name

    def generate_with_adapter(self, adapter_name, prompt, max_new_tokens=256, temperature=0.0):
        self.set_adapter(adapter_name)
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")
        if self.device == "cuda":
            inputs = {k: v.to(f"cuda:{self.gpu_id}") for k, v in inputs.items()}
        else:
            inputs = {k: v.to("cpu") for k, v in inputs.items()}

        do_sample = float(temperature) > 0
        gen_kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def runtime_params(spec, agent_key):
    runtime = spec.get("runtime", {}) or {}
    return (
        ((runtime.get("max_new_tokens", {}) or {}).get(agent_key, 256)),
        ((runtime.get("temperature", {}) or {}).get(agent_key, 0.0)),
    )


def save_jsonl(path: Path, rows):
    make_output_dir(path)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_tool_with_retry(generator, adapter_name, prompt, max_new_tokens, temperature, max_attempts=3):
    attempts = []
    for attempt_idx in range(1, max(1, int(max_attempts)) + 1):
        raw = (
            generator.generate_with_adapter(adapter_name or "tool", prompt, max_new_tokens, temperature)
            if isinstance(generator, MultiLoraTextGenerator)
            else generator.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature)
        )
        parsed = parse_json_safe(raw)
        attempts.append(
            {
                "attempt": attempt_idx,
                "raw": raw,
                "parsed": parsed,
                "parse_ok": bool(parsed),
            }
        )
        if parsed:
            return raw, parsed, attempts, True
    last = attempts[-1] if attempts else {"raw": "", "parsed": {}}
    return last["raw"], last["parsed"], attempts, False


def run_strategy_eval(ctx, generator, output_path, save_generations=None, adapter_name=None):
    spec = ctx["spec"]
    model_path = spec.get("models", {}).get("strategy_lora")
    base_model_path = spec.get("models", {}).get("text_base_model")
    similarity_model_path = resolve_similarity_model_path(spec)
    max_new_tokens, temperature = runtime_params(spec, "strategy")

    generated_rows = []
    metric_pairs = []
    final_state_rows = defaultdict(list)

    for gold in ctx["gold_rows"]:
        prompt = ((gold.get("strategy") or {}).get("prompt") or "").strip()
        if not prompt:
            continue
        raw = (
            generator.generate_with_adapter(adapter_name or "strategy", prompt, max_new_tokens, temperature)
            if isinstance(generator, MultiLoraTextGenerator)
            else generator.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature)
        )
        parsed = get_strategy_payload(parse_json_safe(raw))
        gold_parsed = get_strategy_payload(((gold.get("strategy") or {}).get("parsed") or {}))

        pred_proxy = {"strategy": parsed}
        metric_pairs.append((gold, pred_proxy))

        item = {
            "session_num": gold["session_num"],
            "turn_num": gold["turn_num"],
            "stage_name": gold["stage_name"],
            "prompt": prompt,
            "gold_raw": ((gold.get("strategy") or {}).get("raw_output") or ""),
            "gold_parsed": gold_parsed,
            "pred_raw": raw,
            "pred_parsed": parsed,
            "pred_is_completed": bool(parsed.get("is_completed")),
            "gold_state_after": gold.get("state_after", {}),
        }
        generated_rows.append(item)
        final_state_rows[gold["session_num"]].append(item)

    strategy_metrics = metric_strategy(metric_pairs, similarity_model_path)
    final_state_metrics = metric_final_state_from_generated(final_state_rows, similarity_model_path)

    summary = {
        "agent": "strategy_lora",
        "base_model_path": base_model_path,
        "model_path": model_path,
        "requested_client": ctx.get("requested_client"),
        "resolved_client": ctx.get("resolved_client"),
        "generation": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "generated_rows": len(generated_rows),
        },
        "metrics": {
            "strategy_agent": {k: v for k, v in strategy_metrics.items() if k != "rows"},
            "final_state_ccd": {k: v for k, v in final_state_metrics.items() if k != "rows"},
        },
        "by_session": {},
    }

    for session_num, rows in sorted(final_state_rows.items()):
        session_pairs = []
        for item in rows:
            gold = {
                "session_num": item["session_num"],
                "turn_num": item["turn_num"],
                "stage_name": item["stage_name"],
                "strategy": {"parsed": item["gold_parsed"]},
            }
            pred = {"strategy": item["pred_parsed"]}
            session_pairs.append((gold, pred))
        session_metric = metric_strategy(session_pairs, similarity_model_path)
        summary["by_session"][str(session_num)] = {
            "turns": len(rows),
            "strategy_agent": {k: v for k, v in session_metric.items() if k != "rows"},
        }

    output_path = Path(output_path)
    write_result(output_path, summary)
    generations_path = Path(save_generations or str(output_path).replace(".json", "_generations.jsonl"))
    save_jsonl(generations_path, generated_rows)
    return summary, generations_path


def run_tool_eval(ctx, generator, output_path, save_generations=None, adapter_name=None):
    spec = ctx["spec"]
    model_path = spec.get("models", {}).get("tool_lora")
    base_model_path = spec.get("models", {}).get("text_base_model")
    max_new_tokens, temperature = runtime_params(spec, "tool")

    generated_rows = []
    metric_pairs = []

    for gold in ctx["gold_rows"]:
        gold_tool_block = (gold.get("tool") or {})
        gold_parsed = (gold_tool_block.get("parsed") or {})
        if not bool(gold_tool_block.get("llm_called", False)):
            continue

        prompt = (gold_tool_block.get("prompt") or "").strip()
        if not prompt:
            continue
        raw, parsed, attempts, parse_ok = generate_tool_with_retry(
            generator=generator,
            adapter_name=adapter_name or "tool",
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            max_attempts=3,
        )
        if not parse_ok:
            generated_rows.append(
                {
                    "session_num": gold["session_num"],
                    "turn_num": gold["turn_num"],
                    "stage_name": gold["stage_name"],
                    "prompt": prompt,
                    "gold_raw": ((gold.get("tool") or {}).get("raw_output") or ""),
                    "gold_parsed": gold_parsed,
                    "pred_raw": raw,
                    "pred_parsed": parsed,
                    "candidates": (gold_tool_block.get("candidates") or []),
                    "parse_ok": False,
                    "retry_attempts": attempts,
                    "skipped_from_metrics": True,
                }
            )
            continue

        pred_proxy = {
            "tool_decision": parsed,
            "tool_candidates": (gold_tool_block.get("candidates") or []),
        }
        metric_pairs.append((gold, pred_proxy))
        generated_rows.append(
            {
                "session_num": gold["session_num"],
                "turn_num": gold["turn_num"],
                "stage_name": gold["stage_name"],
                "prompt": prompt,
                "gold_raw": ((gold.get("tool") or {}).get("raw_output") or ""),
                "gold_parsed": gold_parsed,
                "pred_raw": raw,
                "pred_parsed": parsed,
                "candidates": (gold_tool_block.get("candidates") or []),
                "parse_ok": True,
                "retry_attempts": attempts,
                "skipped_from_metrics": False,
            }
        )

    tool_metrics = metric_tool(metric_pairs)
    summary = {
        "agent": "tool_lora",
        "base_model_path": base_model_path,
        "model_path": model_path,
        "requested_client": ctx.get("requested_client"),
        "resolved_client": ctx.get("resolved_client"),
        "generation": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "generated_rows": len(generated_rows),
            "eval_scope": "train_like_llm_called_only",
        },
        "metrics": {
            "tool": {k: v for k, v in tool_metrics.items() if k != "rows"},
        },
        "by_session": {},
    }

    session_map = {}
    for item in generated_rows:
        session_map.setdefault(item["session_num"], []).append(item)
    for session_num, rows in sorted(session_map.items()):
        session_pairs = []
        for item in rows:
            gold = {
                "session_num": item["session_num"],
                "turn_num": item["turn_num"],
                "stage_name": item["stage_name"],
                "tool": {"parsed": item["gold_parsed"]},
            }
            pred = {"tool_decision": item["pred_parsed"], "tool_candidates": item["candidates"]}
            session_pairs.append((gold, pred))
        session_metric = metric_tool(session_pairs)
        summary["by_session"][str(session_num)] = {
            "turns": len(rows),
            "tool": {k: v for k, v in session_metric.items() if k != "rows"},
        }

    output_path = Path(output_path)
    write_result(output_path, summary)
    generations_path = Path(save_generations or str(output_path).replace(".json", "_generations.jsonl"))
    save_jsonl(generations_path, generated_rows)
    return summary, generations_path


def run_homework_eval(ctx, generator, output_path, save_generations=None, adapter_name=None):
    spec = ctx["spec"]
    model_path = spec.get("models", {}).get("homework_lora")
    base_model_path = spec.get("models", {}).get("text_base_model")
    similarity_model_path = resolve_similarity_model_path(spec)
    max_new_tokens, temperature = runtime_params(spec, "homework")

    generated_rows = []
    metric_pairs = []

    for gold in ctx["gold_rows"]:
        homework_block = (gold.get("homework") or {})
        prompt = str(homework_block.get("prompt", "")).strip()
        gold_reference = normalize_text(homework_block.get("reference_homework", ""))
        if not prompt or not gold_reference:
            continue
        raw = (
            generator.generate_with_adapter(adapter_name or "homework", prompt, max_new_tokens, temperature)
            if isinstance(generator, MultiLoraTextGenerator)
            else generator.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature)
        )
        parsed = parse_json_safe(raw)

        pred_reference = normalize_text(parsed.get("reference_homework", ""))
        if not pred_reference:
            # 兼容旧输出格式：若模型历史上填在 next_reference_homework，也纳入文本评测。
            pred_reference = normalize_text(parsed.get("next_reference_homework", ""))

        pred_proxy = {
            "reference_homework": pred_reference,
            "next_reference_homework": "",
        }
        gold_proxy = {
            "session_num": gold["session_num"],
            "turn_num": gold["turn_num"],
            "stage_name": gold["stage_name"],
            "homework": {
                "reference_homework": gold_reference,
                "next_reference_homework": "",
            },
        }
        metric_pairs.append((gold_proxy, pred_proxy))

        generated_rows.append(
            {
                "session_num": gold["session_num"],
                "turn_num": gold["turn_num"],
                "stage_name": gold["stage_name"],
                "prompt": prompt,
                "gold_reference_homework": gold_reference,
                "pred_raw": raw,
                "pred_parsed": parsed,
                "pred_reference_homework": pred_reference,
            }
        )

    homework_metrics = metric_homework(metric_pairs, similarity_model_path)
    summary = {
        "agent": "homework_lora",
        "base_model_path": base_model_path,
        "model_path": model_path,
        "requested_client": ctx.get("requested_client"),
        "resolved_client": ctx.get("resolved_client"),
        "generation": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "generated_rows": len(generated_rows),
            "eval_scope": "prompt_to_reference_homework_only",
        },
        "metrics": {
            "homework_agent": {k: v for k, v in homework_metrics.items() if k != "rows"},
        },
        "by_session": {},
    }

    session_map = {}
    for item in generated_rows:
        session_map.setdefault(item["session_num"], []).append(item)
    for session_num, rows in sorted(session_map.items()):
        session_pairs = []
        for item in rows:
            gold = {
                "session_num": item["session_num"],
                "turn_num": item["turn_num"],
                "stage_name": item["stage_name"],
                "homework": {
                    "reference_homework": item["gold_reference_homework"],
                    "next_reference_homework": "",
                }
            }
            pred = {
                "reference_homework": item["pred_reference_homework"],
                "next_reference_homework": "",
            }
            session_pairs.append((gold, pred))
        session_metric = metric_homework(session_pairs, similarity_model_path)
        summary["by_session"][str(session_num)] = {
            "turns": len(rows),
            "homework_agent": {k: v for k, v in session_metric.items() if k != "rows"},
        }

    output_path = Path(output_path)
    write_result(output_path, summary)
    generations_path = Path(save_generations or str(output_path).replace(".json", "_generations.jsonl"))
    save_jsonl(generations_path, generated_rows)
    return summary, generations_path
