import glob
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import yaml
DEFAULT_DATASET_ROOT = "data/DMTCorpus/eval/dialogues"
DEFAULT_EVAL_CONFIG_PATH = "evaluation/ctrs/ctrs_eval_config.yaml"
SCORE_CHOICES = {str(i) for i in range(0, 7)}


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


def build_session_nums_label(session_nums) -> str:
    nums = _normalize_session_nums(session_nums)
    if not nums:
        return "all_sessions"
    return "_".join(str(x) for x in nums)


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


def normalize_rubric_dir_name(rubric_name: str) -> str:
    text = str(rubric_name or "").strip()
    for suffix in ["_worthless_neg", "_neg", "_worthless"]:
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            break
    return re.sub(r"[^\w\u4e00-\u9fff-]+", "_", text).strip("_") or "ctrs"


def build_eval_output_path(
    output_dir: str,
    rubric_name: str,
    style_id: Optional[Union[int, List[int]]] = None,
    session_nums: Optional[List[int]] = None,
    clients_id: Optional[object] = None,
    start_client_index: Optional[int] = None,
    end_client_index: Optional[int] = None,
) -> Path:
    safe_name = normalize_rubric_dir_name(rubric_name)
    style_ids = _normalize_style_ids(style_id)
    if style_ids:
        style_label = "_".join(str(x) for x in style_ids)
    else:
        style_label = "all"
    session_label = build_session_nums_label(session_nums)
    if clients_id is not None:
        clients_id_label = str(clients_id).strip() or "unknown"
    elif start_client_index is not None or end_client_index is not None:
        start_label = "start" if start_client_index is None else str(int(start_client_index))
        end_label = "end" if end_client_index is None else str(int(end_client_index))
        clients_id_label = f"clients_{start_label}_{end_label}"
    else:
        clients_id_label = "clients_all"
    return Path(output_dir) / safe_name / style_label / session_label / f"{clients_id_label}.json"


def load_eval_config(eval_config_path: str = DEFAULT_EVAL_CONFIG_PATH) -> Dict:
    if not eval_config_path or not os.path.exists(eval_config_path):
        return {}
    with open(eval_config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def build_openai_client(eval_config_path: str = DEFAULT_EVAL_CONFIG_PATH) -> Tuple[object, str]:
    from openai import OpenAI
    cfg = load_eval_config(eval_config_path)
    llm_cfg = cfg.get("llm", {}) if isinstance(cfg, dict) else {}
    api_key = (llm_cfg.get("api_key") if isinstance(llm_cfg, dict) else None) or os.getenv("OPENAI_API_KEY")
    base_url = (llm_cfg.get("base_url") if isinstance(llm_cfg, dict) else None) or os.getenv("OPENAI_BASE_URL")
    model = (llm_cfg.get("model") if isinstance(llm_cfg, dict) else None) or os.environ["OPENAI_MODEL"]
    if not api_key:
        raise RuntimeError("未找到 API Key。请在 evaluation/ctrs/ctrs_eval_config.yaml 的 llm.api_key 或环境变量 OPENAI_API_KEY 中配置。")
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
        # 兼容 datasets_compair: 附带工具使用和来访者情绪动作描述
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
    for fp in files:
        path = Path(fp)
        # path: .../datasets/{style}/{client}/sessionX.json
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
        if session_nums and sn not in set(session_nums):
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
    start_idx = 0 if start_client_index is None else max(0, int(start_client_index))
    end_idx = len(client_ids) if end_client_index is None else max(0, int(end_client_index))
    allowed_client_ids = set(client_ids[start_idx:end_idx])

    rows: List[Dict] = []
    for meta in file_rows:
        if meta["client_id"] not in allowed_client_ids:
            continue
        path = Path(meta["path"])
        raw = _load_json_any(str(path))
        for rec in _extract_dialogue_records(raw):
            dialogue_history = rec.get("dialogue_history", [])
            text = dialogue_history_to_text(dialogue_history)
            if not text:
                continue
            rows.append(
                {
                    "path": str(path),
                    "style_id": meta["style_id"],
                    "client_id": meta["client_id"],
                    "session_num": meta["session_num"],
                    "run_id": rec.get("run_id", ""),
                    "dialogue_text": text,
                    "dialogue_history": dialogue_history,
                }
            )
    return rows


def build_eval_prompt(rubric_name: str, rubric_text: str, dialogue_text: str) -> str:
    return f"""我想要你扮演评估员的角色。你将收到一份治疗师与来访者之间的咨询会谈记录。
你的任务是根据给定标准对治疗师进行评估。
如果你认为评分介于两个描述符之间，请选择中间奇数（1、3、5）。
请遵循以下步骤：
1. 仔细阅读咨询会谈记录。
2. 查看下面提供的评估问题和标准。
3. 在<think> </think>中给出思考过程，在<a> </a>中只输出分数（0-6）。

评估维度：{rubric_name}
评判标准：
{rubric_text}

对话内容：{dialogue_text}
"""


def parse_score(resp_text: str) -> Optional[int]:
    if not isinstance(resp_text, str):
        return None
    m = re.search(r"<a>\s*([0-6])\s*</a>", resp_text)
    if not m:
        return None
    s = m.group(1)
    if s not in SCORE_CHOICES:
        return None
    return int(s)


def evaluate_one(
    client,
    model: str,
    rubric_name: str,
    rubric_text: str,
    dialogue_text: str,
    max_retries: int = 2,
    sleep_seconds: float = 1.0,
) -> Tuple[Optional[int], str]:
    prompt = build_eval_prompt(rubric_name=rubric_name, rubric_text=rubric_text, dialogue_text=dialogue_text)
    last = ""
    for _ in range(max_retries + 1):
        try:
            c = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
            last = c.choices[0].message.content or ""
            score = parse_score(last)
            if score is not None:
                return score, last
        except Exception as e:
            last = f"ERROR: {e}"
        time.sleep(sleep_seconds)
    return None, last


def run_ctrs_eval(
    rubric_name: str,
    rubric_text: str,
    dataset_root: str = DEFAULT_DATASET_ROOT,
    style_id: Optional[Union[int, List[int]]] = None,
    start_client_index: Optional[int] = None,
    end_client_index: Optional[int] = None,
    session_nums: Optional[List[int]] = None,
    sample_size: Optional[int] = None,
    seed: int = 42,
    output_path: Optional[str] = None,
    eval_config_path: Optional[str] = None,
) -> Dict:
    output_dir = ""
    eval_cfg = load_eval_config(eval_config_path or DEFAULT_EVAL_CONFIG_PATH)
    if eval_cfg:
        dataset_root = eval_cfg.get("dataset_root", dataset_root)
        style_id = eval_cfg.get("style_id", style_id)
        start_client_index = eval_cfg.get("start_client_index", start_client_index)
        end_client_index = eval_cfg.get("end_client_index", end_client_index)
        if session_nums is None:
            session_nums = eval_cfg.get("session_nums", session_nums)
        if sample_size is None:
            sample_size = eval_cfg.get("sample_size", sample_size)
        seed = _safe_int(eval_cfg.get("seed", seed), seed)
        output_dir = eval_cfg.get("output_dir", "")
        style_ids_for_output = _normalize_style_ids(style_id)
        if not output_path and output_dir and len(style_ids_for_output) <= 1:
            output_path = str(
                build_eval_output_path(
                    output_dir=output_dir,
                    rubric_name=rubric_name,
                    style_id=style_id,
                    session_nums=session_nums,
                    start_client_index=start_client_index,
                    end_client_index=end_client_index,
                )
            )

    dialogues = load_project_dialogues(
        dataset_root=dataset_root,
        style_id=style_id,
        start_client_index=start_client_index,
        end_client_index=end_client_index,
        session_nums=session_nums,
    )
    if not dialogues:
        raise RuntimeError("未找到可评估的对话，请检查 dataset_root/style_id/client_id/session_nums。")

    random.seed(seed)
    if sample_size is not None and sample_size > 0 and sample_size < len(dialogues):
        dialogues = random.sample(dialogues, sample_size)

    client, model = build_openai_client(eval_config_path=eval_config_path or DEFAULT_EVAL_CONFIG_PATH)
    results = []
    for idx, row in enumerate(dialogues):
        score, raw = evaluate_one(
            client=client,
            model=model,
            rubric_name=rubric_name,
            rubric_text=rubric_text,
            dialogue_text=row["dialogue_text"],
        )
        results.append(
            {
                "index": idx,
                "path": row["path"],
                "style_id": row["style_id"],
                "client_id": row["client_id"],
                "session_num": row["session_num"],
                "score": score,
                "raw": raw,
            }
        )

    valid_scores = [x["score"] for x in results if isinstance(x.get("score"), int)]
    summary = {
        "rubric_name": rubric_name,
        "model": model,
        "sample_size": len(results),
        "style_id": style_id,
        "start_client_index": start_client_index,
        "end_client_index": end_client_index,
        "session_nums": _normalize_session_nums(session_nums),
        "valid_count": len(valid_scores),
        "mean_score": (sum(valid_scores) / len(valid_scores)) if valid_scores else None,
        "distribution": {str(k): valid_scores.count(k) for k in range(0, 7)},
    }
    payload = {"summary": summary, "results": results}

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    elif output_dir:
        style_ids_for_output = _normalize_style_ids(style_id)
        if len(style_ids_for_output) > 1:
            for sid in style_ids_for_output:
                style_results = [x for x in results if x.get("style_id") == sid]
                style_valid_scores = [x["score"] for x in style_results if isinstance(x.get("score"), int)]
                style_summary = dict(summary)
                style_summary.update(
                    {
                        "sample_size": len(style_results),
                        "style_id": sid,
                        "valid_count": len(style_valid_scores),
                        "mean_score": (sum(style_valid_scores) / len(style_valid_scores)) if style_valid_scores else None,
                        "distribution": {str(k): style_valid_scores.count(k) for k in range(0, 7)},
                    }
                )
                style_payload = {"summary": style_summary, "results": style_results}
                style_output_path = build_eval_output_path(
                    output_dir=output_dir,
                    rubric_name=rubric_name,
                    style_id=sid,
                    session_nums=session_nums,
                    start_client_index=start_client_index,
                    end_client_index=end_client_index,
                )
                style_output_path.parent.mkdir(parents=True, exist_ok=True)
                with open(style_output_path, "w", encoding="utf-8") as f:
                    json.dump(style_payload, f, ensure_ascii=False, indent=2)

    return payload
