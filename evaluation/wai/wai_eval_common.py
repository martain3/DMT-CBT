import glob
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import yaml

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = "data/DMTCorpus/eval/dialogues"
DEFAULT_EVAL_CONFIG_PATH = str(BASE_DIR / "wai_eval_config.yaml")
DEFAULT_PROMPT_PATH = str(BASE_DIR / "prompt.yaml")

WAI_ITEM_RANGE = set(range(1, 13))
WAI_SCORE_RANGE = {1, 2, 3, 4, 5}
TASK_ITEMS = [1, 2, 10, 12]
GOAL_ITEMS = [4, 6, 8, 11]
BOND_ITEMS = [3, 5, 7, 9]


def _safe_int(v, default=0):
    try:
        return int(v)
    except Exception:
        return default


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
    for k in ["WAI_PROMPT_CN", "WAI_PROMPT_EN"]:
        v = data.get(k, "")
        out[k] = v if isinstance(v, str) else ""
    return out


def build_openai_client(eval_config_path: str = DEFAULT_EVAL_CONFIG_PATH) -> Tuple[object, str]:
    from openai import OpenAI

    cfg = load_eval_config(eval_config_path)
    llm_cfg = cfg.get("llm", {}) if isinstance(cfg, dict) else {}
    api_key = (llm_cfg.get("api_key") if isinstance(llm_cfg, dict) else None) or os.getenv("OPENAI_API_KEY")
    base_url = (llm_cfg.get("base_url") if isinstance(llm_cfg, dict) else None) or os.getenv("OPENAI_BASE_URL")
    model = (llm_cfg.get("model") if isinstance(llm_cfg, dict) else None) or os.environ["OPENAI_MODEL"]
    if not api_key:
        raise RuntimeError("未找到 API Key。请在 wai_eval_config.yaml 的 llm.api_key 或环境变量 OPENAI_API_KEY 中配置。")
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    return client, model


def _load_json_any(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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
    if not isinstance(item, dict):
        return False
    return ("role" in item) and ("content" in item)


def _is_turn_list(raw) -> bool:
    return isinstance(raw, list) and len(raw) > 0 and all(_is_turn_like(x) for x in raw)


def _extract_dialogue_records(raw):
    # 兼容三种输入：
    # 1) 旧版 dict: {"dialogue_history": [...]}
    # 2) 旧版 list[dict]: [{"dialogue_history": [...]}, ...]
    # 3) 对比数据 list[turn]: [{"role","content","tool_use"/"patient_emotion_action"}, ...]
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
) -> List[Dict]:
    dataset_root = str(dataset_root)
    pattern = os.path.join(dataset_root, "**", "session*.json")
    files = sorted(glob.glob(pattern, recursive=True))
    file_rows: List[Dict] = []

    style_ids = _normalize_style_ids(style_id)
    style_id_set = set(style_ids) if style_ids else None
    session_set = set(_normalize_session_nums(session_nums)) if session_nums else set()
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
        if session_set and sn not in session_set:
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
    # 兼容两种语义：
    # 1) 索引语义（原逻辑）：start/end 作为 client_ids 列表切片下标
    # 2) ID 语义（常见配置）：start/end 作为 client_id 数值区间（含端点）
    allowed_client_ids: set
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
    return rows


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


def parse_wai_scores(resp_text: str) -> Dict[int, int]:
    if not isinstance(resp_text, str):
        return {}
    scores: Dict[int, int] = {}
    for line in resp_text.splitlines():
        m = re.match(r"^\s*(\d{1,2})\s*[:：]\s*([1-5])\s*$", line.strip())
        if not m:
            continue
        q = int(m.group(1))
        s = int(m.group(2))
        if q in WAI_ITEM_RANGE and s in WAI_SCORE_RANGE:
            scores[q] = s
    return scores


def _mean_by_items(scores: Dict[int, int], items: List[int]) -> Optional[float]:
    vals = [scores[i] for i in items if i in scores]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _sum_by_items(scores: Dict[int, int], items: List[int]) -> Optional[int]:
    vals = [scores[i] for i in items if i in scores]
    if not vals:
        return None
    return int(sum(vals))


def summarize_wai(scores: Dict[int, int]) -> Dict:
    total_sum = _sum_by_items(scores, list(range(1, 13)))
    task_sum = _sum_by_items(scores, TASK_ITEMS)
    goal_sum = _sum_by_items(scores, GOAL_ITEMS)
    bond_sum = _sum_by_items(scores, BOND_ITEMS)
    return {
        "answered_count": len(scores),
        "total_sum": total_sum,
        "task_sum": task_sum,
        "goal_sum": goal_sum,
        "bond_sum": bond_sum,
        # 为兼容旧消费方保留均值字段（统计脚本已切换到 sum 口径）
        "total_mean": _mean_by_items(scores, list(range(1, 13))),
        "task_mean": _mean_by_items(scores, TASK_ITEMS),
        "goal_mean": _mean_by_items(scores, GOAL_ITEMS),
        "bond_mean": _mean_by_items(scores, BOND_ITEMS),
        "task_items": TASK_ITEMS,
        "goal_items": GOAL_ITEMS,
        "bond_items": BOND_ITEMS,
    }


def evaluate_one(
    client,
    model: str,
    prompt_template: str,
    dialogue_text: str,
    max_retries: int = 2,
    sleep_seconds: float = 1.0,
) -> Tuple[Dict[int, int], str]:
    prompt = prompt_template.format(diag=dialogue_text)
    last = ""
    for _ in range(max_retries + 1):
        try:
            c = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            last = c.choices[0].message.content or ""
            scores = parse_wai_scores(last)
            if len(scores) >= 8:
                return scores, last
        except Exception as e:
            last = f"ERROR: {e}"
        time.sleep(sleep_seconds)
    return parse_wai_scores(last), last


def run_wai_eval(eval_config_path: str = DEFAULT_EVAL_CONFIG_PATH) -> Dict:
    cfg = load_eval_config(eval_config_path)

    dataset_root = cfg.get("dataset_root", DEFAULT_DATASET_ROOT)
    style_id = cfg.get("style_id", None)
    start_client_index = cfg.get("start_client_index", None)
    end_client_index = cfg.get("end_client_index", None)
    session_nums = cfg.get("session_nums", None)
    sample_size = cfg.get("sample_size", None)
    seed = _safe_int(cfg.get("seed", 42), 42)
    output_dir = cfg.get("output_dir", "evaluation/wai/results")
    prompt_path = cfg.get("prompt_path", DEFAULT_PROMPT_PATH)
    prompt_lang = str(cfg.get("prompt_lang", "cn")).strip().lower()

    print("[WAI评估配置]")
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

    templates = load_prompt_templates(prompt_path)
    prompt_template = templates.get("WAI_PROMPT_CN", "") if prompt_lang != "en" else templates.get("WAI_PROMPT_EN", "")
    if not prompt_template or "{diag}" not in prompt_template:
        raise RuntimeError("WAI prompt 模板缺失或不包含 {diag} 占位符。")

    rows = load_project_dialogues(
        dataset_root=dataset_root,
        style_id=style_id,
        start_client_index=start_client_index,
        end_client_index=end_client_index,
        session_nums=session_nums,
    )
    if not rows:
        raise RuntimeError("未找到可评估对话，请检查 dataset_root/style_id/client/session。")
    print(f"[WAI评估样本] loaded_rows={len(rows)}")
    for sample_idx, row in enumerate(rows[:5], start=1):
        print(
            f"  sample[{sample_idx}] "
            f"style={row.get('style_id')} | "
            f"session={row.get('session_num')} | "
            f"client={row.get('client_id')} | "
            f"path={row.get('path')}"
        )

    random.seed(seed)
    if isinstance(sample_size, int) and sample_size > 0 and sample_size < len(rows):
        rows = random.sample(rows, sample_size)
        print(f"[WAI评估采样] sampled_rows={len(rows)} seed={seed}")
        for sample_idx, row in enumerate(rows[:5], start=1):
            print(
                f"  sampled[{sample_idx}] "
                f"style={row.get('style_id')} | "
                f"session={row.get('session_num')} | "
                f"client={row.get('client_id')} | "
                f"path={row.get('path')}"
            )

    client, model = build_openai_client(eval_config_path=eval_config_path)
    print(f"[WAI评估模型] judge_model={model}")

    results = []
    for idx, row in enumerate(rows):
        print(
            f"[WAI评估进度] {idx + 1}/{len(rows)} | "
            f"style={row.get('style_id')} | "
            f"session={row.get('session_num')} | "
            f"client={row.get('client_id')} | "
            f"path={row.get('path')}"
        )
        scores, raw = evaluate_one(
            client=client,
            model=model,
            prompt_template=prompt_template,
            dialogue_text=row["dialogue_text"],
        )
        wai = summarize_wai(scores)
        item = {
            "index": idx,
            "path": row["path"],
            "style_id": row["style_id"],
            "client_id": row["client_id"],
            "session_num": row["session_num"],
            "answered_items": {str(k): v for k, v in sorted(scores.items())},
            "wai": wai,
            "raw": raw,
        }
        results.append(item)

        out_path = build_eval_output_path(
            output_dir=output_dir,
            metric_name="WAI",
            style_id=row["style_id"],
            session_num=row["session_num"],
            client_id=row["client_id"],
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump([item], f, ensure_ascii=False, indent=2)

    valid_total_sum = [
        x.get("wai", {}).get("total_sum")
        for x in results
        if isinstance(x.get("wai", {}).get("total_sum"), (int, float))
    ]
    valid_task_sum = [
        x.get("wai", {}).get("task_sum")
        for x in results
        if isinstance(x.get("wai", {}).get("task_sum"), (int, float))
    ]
    valid_goal_sum = [
        x.get("wai", {}).get("goal_sum")
        for x in results
        if isinstance(x.get("wai", {}).get("goal_sum"), (int, float))
    ]
    valid_bond_sum = [
        x.get("wai", {}).get("bond_sum")
        for x in results
        if isinstance(x.get("wai", {}).get("bond_sum"), (int, float))
    ]
    summary = {
        "model": model,
        "prompt_lang": prompt_lang,
        "sample_size": len(results),
        "style_id": style_id,
        "start_client_index": start_client_index,
        "end_client_index": end_client_index,
        "session_nums": _normalize_session_nums(session_nums),
        "valid_total_count": len(valid_total_sum),
        "sum_total": int(sum(valid_total_sum)) if valid_total_sum else None,
        "sum_task": int(sum(valid_task_sum)) if valid_task_sum else None,
        "sum_goal": int(sum(valid_goal_sum)) if valid_goal_sum else None,
        "sum_bond": int(sum(valid_bond_sum)) if valid_bond_sum else None,
    }

    summary_path = Path(output_dir) / "WAI" / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary}, f, ensure_ascii=False, indent=2)

    return {"summary": summary, "results": results}
