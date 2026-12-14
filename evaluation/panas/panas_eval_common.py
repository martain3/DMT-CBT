import glob
import importlib.util
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import yaml

DEFAULT_DATASET_ROOT = "data/DMTCorpus/eval/dialogues"
DEFAULT_EVAL_CONFIG_PATH = "evaluation/panas/panas_eval_config.yaml"
DEFAULT_PROMPT_PATH = "evaluation/panas/prompt.yaml"
DEFAULT_CLIENT_PROFILE_PATH = "data/Client_Case/clients_profile.json"
DEFAULT_INTERACTION_CONFIG_PATH = "framework/config.yaml"

POSITIVE_EMOTIONS = [
    "Interested", "Excited", "Strong", "Enthusiastic", "Proud",
    "Alert", "Inspired", "Determined", "Attentive", "Active",
]
NEGATIVE_EMOTIONS = [
    "Distressed", "Upset", "Guilty", "Scared", "Hostile",
    "Irritable", "Ashamed", "Nervous", "Jittery", "Afraid",
]
ALL_EMOTIONS = POSITIVE_EMOTIONS + NEGATIVE_EMOTIONS
EMOTION_SET = set(ALL_EMOTIONS)
PANAS_SCORE_RANGE = {1, 2, 3, 4, 5}


def _safe_int(v, default=0):
    try:
        return int(v)
    except Exception:
        return default


def _safe_float(v, default=None):
    try:
        return float(v)
    except Exception:
        return default


def _sort_mixed_value(v):
    sv = str(v)
    return (0, int(sv)) if sv.isdigit() else (1, sv)


def _normalize_session_nums(session_nums) -> List[int]:
    if session_nums is None:
        return []
    if isinstance(session_nums, int):
        return [session_nums]
    if not isinstance(session_nums, list):
        return []
    out = []
    for x in session_nums:
        try:
            out.append(int(x))
        except Exception:
            continue
    return out


def _normalize_style_ids(style_id) -> List[int]:
    if style_id is None:
        return []
    if isinstance(style_id, int):
        return [style_id]
    if not isinstance(style_id, list):
        return []
    out = []
    for x in style_id:
        try:
            out.append(int(x))
        except Exception:
            continue
    return sorted(set(out))


def load_eval_config(eval_config_path: str = DEFAULT_EVAL_CONFIG_PATH) -> Dict:
    if not eval_config_path or not os.path.exists(eval_config_path):
        return {}
    with open(eval_config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def load_prompt_templates(prompt_path: str = DEFAULT_PROMPT_PATH) -> Dict[str, str]:
    if not prompt_path or not os.path.exists(prompt_path):
        return {}
    with open(prompt_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        return {}
    out = {}
    for k in [
        "PANAS_PROMPT_CN_0",
        "PANAS_PROMPT_CN_1",
        "PANAS_PROMPT_CN_2",
        "PANAS_PROMPT_EN_0",
        "PANAS_PROMPT_EN_1",
        "PANAS_PROMPT_EN_2",
    ]:
        v = data.get(k, "")
        out[k] = v if isinstance(v, str) else ""
    return out


def build_openai_client(eval_config_path: str = DEFAULT_EVAL_CONFIG_PATH) -> Tuple[object, str]:
    from openai import OpenAI

    cfg = load_eval_config(eval_config_path)
    llm_cfg = cfg.get("llm", {}) if isinstance(cfg, dict) else {}
    if not isinstance(llm_cfg, dict):
        llm_cfg = {}
    api_key = llm_cfg.get("api_key") or os.getenv("OPENAI_API_KEY")
    base_url = llm_cfg.get("base_url") or os.getenv("OPENAI_BASE_URL")
    model = llm_cfg.get("model") or os.environ["OPENAI_MODEL"]
    if not api_key:
        raise RuntimeError("未找到 API Key。请在 panas_eval_config.yaml 的 llm.api_key 或环境变量 OPENAI_API_KEY 中配置。")
    client_options = {}
    if llm_cfg.get("timeout_seconds") is not None:
        client_options["timeout"] = float(llm_cfg["timeout_seconds"])
    if llm_cfg.get("sdk_max_retries") is not None:
        client_options["max_retries"] = int(llm_cfg["sdk_max_retries"])
    client = OpenAI(api_key=api_key, base_url=base_url, **client_options)
    return client, model


def _load_json_any(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_client_profiles(profile_path: str = DEFAULT_CLIENT_PROFILE_PATH) -> Dict[str, Dict]:
    if not profile_path or not os.path.exists(profile_path):
        return {}
    try:
        data = _load_json_any(profile_path)
    except Exception:
        return {}
    if not isinstance(data, list):
        return {}
    out = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("client_id", "")).strip()
        if cid:
            out[cid] = item
    return out


def _load_interaction_helpers():
    module_path = "framework/function.py"
    spec = importlib.util.spec_from_file_location("cbt_session_code_function", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 interaction helper 模块: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.normalize_client_profile, module.pick_situation_for_session


def _load_style_list(config_path: str = DEFAULT_INTERACTION_CONFIG_PATH) -> List[str]:
    if not config_path or not os.path.exists(config_path):
        return []
    try:
        cfg = load_eval_like_yaml(config_path)
    except Exception:
        return []
    raw = cfg.get("style_list", [])
    if isinstance(raw, list):
        return [str(x).strip() for x in raw]
    return []


def load_eval_like_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _resolve_style_text(style_id: object, style_list: List[str]) -> str:
    try:
        idx = int(style_id)
    except Exception:
        idx = -1
    if 0 <= idx < len(style_list):
        return style_list[idx]
    return ""


def _iter_session_records(raw):
    if isinstance(raw, dict):
        return [raw]
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    return []


def _normalize_role(role: str) -> str:
    if role in {"assistant", "Therapist"}:
        return "therapist"
    if role in {"user", "Client"}:
        return "client"
    return str(role or "").strip().lower() or "unknown"


def _is_turn_like(item: Dict) -> bool:
    return isinstance(item, dict) and ("role" in item) and ("content" in item)


def _is_turn_list(raw) -> bool:
    return isinstance(raw, list) and len(raw) > 0 and all(_is_turn_like(x) for x in raw)


def _extract_dialogue_records(raw):
    if isinstance(raw, dict):
        dh = raw.get("dialogue_history", [])
        if isinstance(dh, list):
            return [{"dialogue_history": dh, "run_id": raw.get("run_id", "")}]
        return []

    if _is_turn_list(raw):
        return [{"dialogue_history": raw, "run_id": ""}]

    rows = []
    for x in _iter_session_records(raw):
        dh = x.get("dialogue_history", []) if isinstance(x, dict) else []
        if isinstance(dh, list):
            rows.append({"dialogue_history": dh, "run_id": x.get("run_id", "")})
    return rows


def dialogue_history_to_text(dialogue_history: List[Dict]) -> str:
    turns = [t for t in (dialogue_history or []) if isinstance(t, dict)]
    if turns:
        last_role = _normalize_role(turns[-1].get("role", ""))
        if last_role == "client":
            turns = turns[:-1]

    lines = []
    for t in turns:
        role = _normalize_role(t.get("role", ""))
        content = str(t.get("content", "")).strip()
        if not content:
            continue
        if role == "therapist":
            tool_use = str(t.get("tool_use", "")).strip()
            if tool_use and tool_use.lower() != "null":
                content = f"[tool_use] {tool_use} [utterance] {content}"
        elif role == "client":
            emo_act = str(t.get("patient_emotion_action", "")).strip()
            if emo_act and emo_act.lower() != "null":
                content = f"[patient_emotion_action] {emo_act} [utterance] {content}"
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def load_project_dialogues(
    dataset_root: str = DEFAULT_DATASET_ROOT,
    style_id: Optional[Union[int, List[int]]] = None,
    start_client_index: Optional[int] = None,
    end_client_index: Optional[int] = None,
    session_nums: Optional[List[int]] = None,
    include_pre_session: bool = False,
) -> List[Dict]:
    dataset_root = str(dataset_root)
    pattern = os.path.join(dataset_root, "**", "session*.json")
    files = sorted(glob.glob(pattern, recursive=True))
    file_rows: List[Dict] = []

    style_ids = _normalize_style_ids(style_id)
    style_id_set = set(style_ids) if style_ids else None
    session_set = set(_normalize_session_nums(session_nums)) if session_nums else set()
    pre_session_only = include_pre_session and session_set == {0}

    for fp in files:
        path = Path(fp)
        parts = path.parts
        if len(parts) < 4:
            continue
        try:
            sid = _safe_int(parts[-3], -1)
            cid = _safe_int(parts[-2], -1)
            sn = _safe_int(path.stem.replace("session", ""), -1)
        except Exception:
            continue
        if style_id_set is not None and sid not in style_id_set:
            continue
        # A baseline-only run uses Session 1 to identify the case–style pairs.
        if session_set and sn not in session_set and not (pre_session_only and sn == 1):
            continue
        file_rows.append(
            {
                "path": str(path),
                "style_id": sid,
                "client_id": cid,
                "session_num": sn,
            }
        )

    client_ids = sorted({row["client_id"] for row in file_rows})
    if start_client_index is None and end_client_index is None:
        allowed_client_ids = set(client_ids)
    else:
        s_raw = 0 if start_client_index is None else int(start_client_index)
        e_raw = (len(client_ids) - 1) if end_client_index is None else int(end_client_index)
        max_idx = len(client_ids) - 1
        if s_raw > max_idx or e_raw > max_idx:
            lo = min(s_raw, e_raw)
            hi = max(s_raw, e_raw)
            allowed_client_ids = {cid for cid in client_ids if lo <= cid <= hi}
        else:
            start_idx = max(0, s_raw)
            end_idx = max(0, e_raw)
            allowed_client_ids = set(client_ids[start_idx:end_idx])

    rows: List[Dict] = []
    for meta in file_rows:
        if meta["client_id"] not in allowed_client_ids:
            continue
        raw = _load_json_any(meta["path"])
        for rec in _extract_dialogue_records(raw):
            dialogue_history = rec.get("dialogue_history", [])
            text = dialogue_history_to_text(dialogue_history)
            if not text:
                continue
            rows.append(
                {
                    "path": meta["path"],
                    "style_id": meta["style_id"],
                    "client_id": meta["client_id"],
                    "session_num": meta["session_num"],
                    "run_id": rec.get("run_id", ""),
                    "dialogue_text": text,
                    "dialogue_history": dialogue_history,
                }
            )

    if include_pre_session:
        existing_keys = {
            (row["style_id"], row["client_id"], row["session_num"], row.get("run_id", ""))
            for row in rows
        }
        style_values = sorted({row["style_id"] for row in rows}, key=lambda x: _sort_mixed_value(x))
        client_values = sorted({row["client_id"] for row in rows}, key=lambda x: _sort_mixed_value(x))
        for sid in style_values:
            for cid in client_values:
                if cid not in allowed_client_ids:
                    continue
                key = (sid, cid, 0, "")
                if key in existing_keys:
                    continue
                rows.append(
                    {
                        "path": f"[pre_session] style={sid} client={cid} session=0",
                        "style_id": sid,
                        "client_id": cid,
                        "session_num": 0,
                        "run_id": "",
                        "dialogue_text": "",
                        "dialogue_history": [],
                    }
                )
    if pre_session_only:
        rows = [row for row in rows if row["session_num"] == 0]
    rows.sort(key=lambda x: (x["style_id"], x["client_id"], x["session_num"], x.get("run_id", "")))
    return rows


def _join_list_field(v) -> str:
    if isinstance(v, list):
        return "；".join(str(x).strip() for x in v if str(x).strip())
    return str(v or "").strip()


def build_client_prompt_fields(
    raw_profile: Dict,
    session_num: int,
    style_text: str,
) -> Dict[str, str]:
    normalize_client_profile, pick_situation_for_session = _load_interaction_helpers()
    normalized = normalize_client_profile(raw_profile if isinstance(raw_profile, dict) else {})
    effective_session_num = 1 if session_num <= 1 else session_num
    situation = pick_situation_for_session(normalized, effective_session_num) if effective_session_num > 1 else {}
    return {
        "history": _join_list_field(normalized.get("history", "")),
        "core_belief": _join_list_field(normalized.get("core_belief", "")),
        "problem": str(normalized.get("problem", "")).strip(),
        "style": str(style_text or "").strip(),
        "intermediate_belief": str(situation.get("intermediate_belief", "")).strip(),
        "strategies": str(situation.get("strategies", "")).strip(),
        "situation": str(situation.get("situation", "")).strip(),
        "automatic_thought": str(situation.get("automatic_thought", "")).strip(),
        "emotion": _join_list_field(situation.get("emotion", "")),
        "behavior": str(situation.get("behavior", "")).strip(),
    }


def build_eval_output_path(
    output_dir: str,
    metric_name: str,
    style_id: object,
    session_num: object,
    client_id: object,
) -> Path:
    style_label = str(style_id).strip() if style_id is not None else "all"
    session_label = str(session_num).strip() if session_num is not None else "all_sessions"
    client_label = str(client_id).strip() if client_id is not None else "unknown"
    return Path(output_dir) / metric_name / style_label / session_label / f"{client_label}.json"


def parse_panas_response(resp_text: str) -> Dict[str, Dict]:
    if not isinstance(resp_text, str):
        return {}
    out: Dict[str, Dict] = {}
    for raw_line in resp_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        emotion = parts[0]
        score_text = parts[-1]
        explanation = ",".join(parts[1:-1]).strip()
        if emotion not in EMOTION_SET:
            continue
        try:
            score = int(score_text)
        except Exception:
            continue
        if score not in PANAS_SCORE_RANGE:
            continue
        out[emotion] = {
            "score": score,
            "explanation": explanation,
        }
    return out


def summarize_panas(scores: Dict[str, Dict]) -> Dict:
    positive_scores = [scores[e]["score"] for e in POSITIVE_EMOTIONS if e in scores]
    negative_scores = [scores[e]["score"] for e in NEGATIVE_EMOTIONS if e in scores]
    positive_sum = sum(positive_scores) if positive_scores else None
    negative_sum = sum(negative_scores) if negative_scores else None
    positive_mean = (positive_sum / len(positive_scores)) if positive_scores else None
    negative_mean = (negative_sum / len(negative_scores)) if negative_scores else None
    return {
        "answered_count": len(scores),
        "positive_sum": positive_sum,
        "negative_sum": negative_sum,
        "positive_mean": positive_mean,
        "negative_mean": negative_mean,
        "positive_emotions": POSITIVE_EMOTIONS,
        "negative_emotions": NEGATIVE_EMOTIONS,
    }


def format_previous_panas(scores: Dict[str, Dict]) -> str:
    if not isinstance(scores, dict) or not scores:
        return "无"
    lines = []
    for emo in ALL_EMOTIONS:
        item = scores.get(emo)
        if not isinstance(item, dict):
            continue
        score = item.get("score")
        lines.append(f"{emo}: {score}")
    return "\n".join(lines) if lines else "无"


def evaluate_one(
    client,
    model: str,
    prompt_template: str,
    prompt_values: Dict[str, str],
    max_retries: int = 2,
    sleep_seconds: float = 1.0,
) -> Tuple[Dict[str, Dict], str]:
    safe_values = {k: ("" if v is None else str(v)) for k, v in (prompt_values or {}).items()}
    prompt = prompt_template.format(**safe_values)
    last = ""
    for attempt in range(1, max_retries + 2):
        try:
            c = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            last = c.choices[0].message.content or ""
            scores = parse_panas_response(last)
            if len(scores) >= 10:
                return scores, last
            failure = f"仅解析到 {len(scores)} 个条目"
        except Exception as e:
            status = getattr(e, "status_code", None)
            failure = type(e).__name__ if status is None else f"{type(e).__name__} (HTTP {status})"
            last = f"ERROR: {failure}"
            if status in (401, 403, 404):
                raise RuntimeError(f"PANAS API 请求失败 ({failure})") from None
        print(f"[PANAS 请求] 第 {attempt}/{max_retries + 1} 次未完成: {failure}")
        if attempt <= max_retries:
            time.sleep(sleep_seconds)
    return parse_panas_response(last), last


def run_panas_eval(eval_config_path: str = DEFAULT_EVAL_CONFIG_PATH) -> Dict:
    cfg = load_eval_config(eval_config_path)

    dataset_root = cfg.get("dataset_root", DEFAULT_DATASET_ROOT)
    style_id = cfg.get("style_id", None)
    start_client_index = cfg.get("start_client_index", None)
    end_client_index = cfg.get("end_client_index", None)
    session_nums = cfg.get("session_nums", None)
    sample_size = cfg.get("sample_size", None)
    seed = _safe_int(cfg.get("seed", 42), 42)
    output_dir = cfg.get("output_dir", "evaluation/panas/results")
    prompt_path = cfg.get("prompt_path", DEFAULT_PROMPT_PATH)
    prompt_lang = str(cfg.get("prompt_lang", "cn")).strip().lower()
    client_profile_path = cfg.get("client_profile_path", DEFAULT_CLIENT_PROFILE_PATH)
    interaction_config_path = cfg.get("interaction_config_path", DEFAULT_INTERACTION_CONFIG_PATH)
    max_retries = _safe_int(cfg.get("max_retries", 2), 2)
    sleep_seconds = _safe_float(cfg.get("sleep_seconds", 1.0), 1.0)

    client_profiles = _load_client_profiles(client_profile_path)
    style_list = _load_style_list(interaction_config_path)
    templates = load_prompt_templates(prompt_path)
    prompt_key_0 = "PANAS_PROMPT_CN_0" if prompt_lang == "cn" else "PANAS_PROMPT_EN_0"
    prompt_key_1 = "PANAS_PROMPT_CN_1" if prompt_lang == "cn" else "PANAS_PROMPT_EN_1"
    prompt_key_2 = "PANAS_PROMPT_CN_2" if prompt_lang == "cn" else "PANAS_PROMPT_EN_2"
    prompt_template_0 = templates.get(prompt_key_0, "")
    prompt_template_1 = templates.get(prompt_key_1, "")
    prompt_template_2 = templates.get(prompt_key_2, "")
    if not prompt_template_0:
        raise RuntimeError(f"prompt 缺失: {prompt_key_0} @ {prompt_path}")
    if not prompt_template_1:
        raise RuntimeError(f"prompt 缺失: {prompt_key_1} @ {prompt_path}")
    if not prompt_template_2:
        raise RuntimeError(f"prompt 缺失: {prompt_key_2} @ {prompt_path}")

    client, model = build_openai_client(eval_config_path=eval_config_path)

    rows = load_project_dialogues(
        dataset_root=dataset_root,
        style_id=style_id,
        start_client_index=start_client_index,
        end_client_index=end_client_index,
        session_nums=session_nums,
        include_pre_session=(session_nums is None or 0 in set(_normalize_session_nums(session_nums))),
    )

    random.seed(seed)
    if sample_size is not None and int(sample_size) > 0 and int(sample_size) < len(rows):
        rows = random.sample(rows, int(sample_size))
        rows.sort(key=lambda x: (x["style_id"], x["client_id"], x["session_num"], x.get("run_id", "")))

    print("[PANAS评估配置]")
    print(f"- eval_config_path: {eval_config_path}")
    print(f"- dataset_root: {dataset_root}")
    print(f"- output_dir: {output_dir}")
    print(f"- prompt_path: {prompt_path}")
    print(f"- prompt_lang: {prompt_lang}")
    print(f"- style_id: {style_id}")
    print(f"- start_client_index: {start_client_index}")
    print(f"- end_client_index: {end_client_index}")
    print(f"- session_nums: {session_nums}")
    print(f"- sample_size: {sample_size}")
    print(f"- loaded_rows: {len(rows)}")
    print(f"- judge_model: {model}")

    results_root = Path(output_dir)
    results_root.mkdir(parents=True, exist_ok=True)

    previous_scores_map: Dict[Tuple[int, int], Dict[str, Dict]] = {}
    written = []

    for idx, row in enumerate(rows, start=1):
        style_val = row.get("style_id")
        client_val = row.get("client_id")
        session_val = row.get("session_num")
        profile = client_profiles.get(str(client_val), {})
        style_text = _resolve_style_text(style_val, style_list)
        profile_fields = build_client_prompt_fields(profile, int(session_val), style_text)
        key = (style_val, client_val)
        last_scores = previous_scores_map.get(key, {})
        if int(session_val) == 0:
            prompt_template = prompt_template_0
            prompt_version = 0
        elif int(session_val) == 1:
            prompt_template = prompt_template_1
            prompt_version = 1
        else:
            prompt_template = prompt_template_2
            prompt_version = 2
        has_previous = bool(last_scores) and "{last_panas}" in prompt_template

        prompt_values = {
            **profile_fields,
            "last_panas": format_previous_panas(last_scores),
            "content": row.get("dialogue_text", ""),
        }

        print(
            f"[PANAS评估进度] {idx}/{len(rows)} "
            f"style={style_val} client={client_val} session={session_val} "
            f"| previous={'none' if not has_previous else 'yes'}"
        )
        print(f"[PANAS评估位置] dataset={row.get('path')}")

        scores, raw_text = evaluate_one(
            client=client,
            model=model,
            prompt_template=prompt_template,
            prompt_values=prompt_values,
            max_retries=max_retries,
            sleep_seconds=sleep_seconds,
        )
        summary = summarize_panas(scores)

        prev_summary = summarize_panas(last_scores) if last_scores else {}
        delta_positive_sum = None
        delta_negative_sum = None
        delta_positive_mean = None
        delta_negative_mean = None
        if prev_summary:
            if summary.get("positive_sum") is not None and prev_summary.get("positive_sum") is not None:
                delta_positive_sum = summary["positive_sum"] - prev_summary["positive_sum"]
            if summary.get("negative_sum") is not None and prev_summary.get("negative_sum") is not None:
                delta_negative_sum = summary["negative_sum"] - prev_summary["negative_sum"]
            if summary.get("positive_mean") is not None and prev_summary.get("positive_mean") is not None:
                delta_positive_mean = summary["positive_mean"] - prev_summary["positive_mean"]
            if summary.get("negative_mean") is not None and prev_summary.get("negative_mean") is not None:
                delta_negative_mean = summary["negative_mean"] - prev_summary["negative_mean"]

        payload = {
            "style_id": style_val,
            "client_id": client_val,
            "session_num": session_val,
            "path": row.get("path"),
            "run_id": row.get("run_id", ""),
            "prompt_version": prompt_version,
            "previous_session_connected": has_previous,
            "panas_scores": scores,
            "panas": summary,
            "delta_from_previous": {
                "positive_sum": delta_positive_sum,
                "negative_sum": delta_negative_sum,
                "positive_mean": delta_positive_mean,
                "negative_mean": delta_negative_mean,
            },
            "raw_response": raw_text,
        }

        output_path = build_eval_output_path(
            output_dir=output_dir,
            metric_name="PANAS",
            style_id=style_val,
            session_num=session_val,
            client_id=client_val,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(str(output_path))

        if scores:
            previous_scores_map[key] = scores

    summary = {
        "written_files": len(written),
        "output_dir": str(results_root),
        "metric": "PANAS",
    }
    return {"summary": summary, "written_paths": written}
