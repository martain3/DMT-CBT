#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Use configured LLM API to rewrite full dialogue_history with same meaning.

Key behavior:
- Rewrite one whole session dialogue in a single LLM call (not sentence-by-sentence)
- Keep role/order/turn count unchanged
- Validate rewritten length (global + per-turn); fallback to original when invalid
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from typing import Dict, List, Tuple

from function import load_config, setup_llm_from_config, call_llm, parse_json_safe


def map_output_path(in_path: str, input_root: str, output_root: str) -> str:
    rel = os.path.relpath(in_path, input_root)
    return os.path.join(output_root, rel)


def load_rewrite_settings(path: str) -> Dict[str, object]:
    if not path or not os.path.exists(path):
        return {}
    data = load_config(path)
    if not isinstance(data, dict):
        return {}
    section = data.get("rewrite", data)
    return section if isinstance(section, dict) else {}


def _to_int_or_none(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _parse_session_list(v) -> List[int]:
    if isinstance(v, list):
        seq = v
    else:
        seq = [v]
    out = []
    seen = set()
    for x in seq:
        n = _to_int_or_none(x)
        if n is None or n < 1 or n in seen:
            continue
        out.append(n)
        seen.add(n)
    return out


def _parse_path_ids(path: str, input_root: str) -> Tuple[int, int, int]:
    """
    Expect path like: {input_root}/{style_id}/{client_id}/session{X}.json
    Return (-1, -1, -1) if parse failed.
    """
    rel = os.path.relpath(path, input_root)
    parts = rel.split(os.sep)
    if len(parts) < 3:
        return -1, -1, -1
    style_id = _to_int_or_none(parts[0])
    client_id = _to_int_or_none(parts[1])
    m = re.match(r"session(\d+)\.json$", parts[2])
    session_num = int(m.group(1)) if m else None
    if style_id is None or client_id is None or session_num is None:
        return -1, -1, -1
    return style_id, client_id, session_num


def filter_files_by_scope(
    files: List[str],
    input_root: str,
    style_id: int | None,
    start_client_index: int | None,
    end_client_index: int | None,
    current_session: List[int],
) -> List[str]:
    out = []
    session_set = set(current_session or [])
    for p in files:
        sid, cid, sess = _parse_path_ids(p, input_root)
        if sid < 0:
            continue
        if style_id is not None and sid != style_id:
            continue
        if start_client_index is not None and cid < start_client_index:
            continue
        if end_client_index is not None and cid > end_client_index:
            continue
        if session_set and sess not in session_set:
            continue
        out.append(p)
    return out


def build_rewrite_prompt(history: List[dict]) -> str:
    payload = json.dumps(history, ensure_ascii=False)
    return f"""

你是一位拥有20年临床经验的资深认知行为流派（CBT）督导师，同时也是心理咨询AI对话系统的数据集构建专家。
我将提供一段 CBT 心理咨询对话记录。请在“仅优化表达”的前提下进行重写，去除模板腔并提升自然度，但保持临床语义与结构稳定，可直接用于大模型 SFT。

硬性约束（必须遵守，优先级最高）
1) 只允许改写 content；必须保持 role、顺序、轮次数量完全一致。
2) 不得新增或删除任何轮次，不得合并或拆分轮次。
3) 不得改动事实与关键信息：时间、次数、数字、人物关系、作业内容、工具名称（如“这张图”“这张表”）必须保留。
4) 不得改变来访者立场、情绪方向、强度等级；不得改变治疗师的干预意图。
5) 不输出解释，不输出思考过程，只输出指定 JSON。

默认重写目标（全局生效）
1) 去模板化与高级共情：
- 避免治疗师机械起手（“我注意到/我能感觉到/我听到你说”高频重复）。
- 优先使用自然口语化的复述、情感反映、聚焦式回应。
2) 语言纯净度：
- 删除无意义口癖（如“嗯……”“其实……”）和重复赘词。
- 保持中文自然口语，避免机器翻译腔。
3) 语义保真：
- 不引入新信息，不删关键临床信息（CCD 相关线索尽量原样保留）。

条件触发优化（仅在检测到模式时触发）
1) 家庭作业死循环修复：
- 仅当对话尾部出现“治疗师反复劝作业、来访者重复担忧但未推进”的循环时，才进行节奏压缩。
- 压缩方式：在不改变轮次前提下，将重复句改写为更有推进性的表达；治疗师可用“降阶任务”语言达成收束。
- 若未出现该模式，禁止强行收尾或改写节奏。

Output Format
请输出 JSON 对象，严格格式：
{{
  "dialogue_history": [
    {{
      "role": "assistant",
      "content": "..."
    }},
    {{
      "role": "user",
      "content": "..."
    }}
  ]
}}

Input Dialogue
{payload}
""".strip()


def llm_rewrite_history(history: List[dict]) -> List[dict]:
    prompt = build_rewrite_prompt(history=history)
    raw = call_llm(prompt)
    data = parse_json_safe(raw)
    rewritten = data.get("dialogue_history") if isinstance(data, dict) else None
    return rewritten if isinstance(rewritten, list) else []


def _safe_len(s: str) -> int:
    return len((s or "").strip())


def validate_rewrite_lengths(
    original: List[dict],
    rewritten: List[dict],
    global_min_ratio: float,
    global_max_ratio: float,
    per_turn_min_ratio: float,
    per_turn_max_ratio: float,
) -> Tuple[bool, str]:
    if len(original) != len(rewritten):
        return False, f"turn_count_mismatch: {len(original)} vs {len(rewritten)}"

    orig_total = 0
    new_total = 0
    for i, (o, n) in enumerate(zip(original, rewritten), start=1):
        o_role = o.get("role")
        n_role = n.get("role")
        if o_role != n_role:
            return False, f"role_mismatch_at_{i}: {o_role} vs {n_role}"
        o_txt = str(o.get("content", "") or "")
        n_txt = str(n.get("content", "") or "")

        # Only enforce ratio for human dialogue roles.
        if o_role in ("assistant", "user"):
            o_nonempty = bool(o_txt.strip())
            n_nonempty = bool(n_txt.strip())
            # 原文为空：允许保持为空；禁止凭空新增文本
            if not o_nonempty:
                if n_nonempty:
                    return False, f"unexpected_new_content_at_{i}"
                continue
            # 原文非空：改写后不能为空
            if not n_nonempty:
                return False, f"empty_content_at_{i}"
            o_len = max(1, _safe_len(o_txt))
            n_len = _safe_len(n_txt)
            ratio = n_len / o_len
            if ratio < per_turn_min_ratio or ratio > per_turn_max_ratio:
                return False, f"per_turn_ratio_out_at_{i}:{ratio:.3f}"
            orig_total += o_len
            new_total += n_len

    if orig_total <= 0:
        return True, "ok_no_text"
    g_ratio = new_total / orig_total
    if g_ratio < global_min_ratio or g_ratio > global_max_ratio:
        return False, f"global_ratio_out:{g_ratio:.3f}"
    return True, "ok"


def merge_rewrite_with_guards(
    original: List[dict],
    rewritten: List[dict],
    per_turn_min_ratio: float,
    per_turn_max_ratio: float,
) -> Tuple[List[dict], Dict[str, int], str]:
    """
    Soft guard:
    - turn count / role mismatch -> full fallback
    - per turn empty or ratio out -> fallback only this turn
    """
    if len(original) != len(rewritten):
        return original, {"kept_rewrite": 0, "fallback_turns": 0, "invalid_turns": 0}, "turn_count_mismatch_full_fallback"

    merged = []
    kept_rewrite = 0
    fallback_turns = 0
    invalid_turns = 0

    for i, (o, n) in enumerate(zip(original, rewritten), start=1):
        o_role = o.get("role")
        n_role = n.get("role")
        o_txt = str(o.get("content", "") or "")
        n_txt = str(n.get("content", "") or "")

        if o_role != n_role:
            return original, {"kept_rewrite": 0, "fallback_turns": 0, "invalid_turns": 0}, f"role_mismatch_at_{i}_full_fallback"

        if o_role in ("assistant", "user"):
            # 原文为空：固定保留为空，不接受凭空新增文本
            if not o_txt.strip():
                merged.append({"role": o_role, "content": o_txt})
                fallback_turns += 1
                if n_txt.strip():
                    invalid_turns += 1
                continue
            o_len = max(1, _safe_len(o_txt))
            n_len = _safe_len(n_txt)
            ratio = n_len / o_len
            invalid = (not n_txt.strip()) or (ratio < per_turn_min_ratio or ratio > per_turn_max_ratio)
            if invalid:
                merged.append({"role": o_role, "content": o_txt})
                fallback_turns += 1
                invalid_turns += 1
            else:
                merged.append({"role": o_role, "content": n_txt})
                if n_txt != o_txt:
                    kept_rewrite += 1
                else:
                    fallback_turns += 1
        else:
            # non user/assistant: keep rewritten if available else original
            merged.append({"role": o_role, "content": n_txt if n_txt else o_txt})

    return merged, {"kept_rewrite": kept_rewrite, "fallback_turns": fallback_turns, "invalid_turns": invalid_turns}, "ok_partial_merge"


def rewrite_file(
    in_path: str,
    out_path: str,
    global_min_ratio: float = 0.85,
    global_max_ratio: float = 1.20,
    per_turn_min_ratio: float = 0.70,
    per_turn_max_ratio: float = 1.35,
) -> Dict[str, int]:
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    history: List[dict] = data.get("dialogue_history", [])
    rewritten = llm_rewrite_history(history)
    stats = {"turns": 0, "rewritten_turns": 0, "fallback_kept": 0, "validation": "ok"}
    for t in history:
        if t.get("role") in ("assistant", "user") and str(t.get("content", "")).strip():
            stats["turns"] += 1

    if not rewritten:
        stats["fallback_kept"] = stats["turns"]
        stats["validation"] = "llm_empty_or_parse_failed"
    else:
        # 先做逐句软保护（坏句回退，其他保留）
        merged, mstats, mreason = merge_rewrite_with_guards(
            original=history,
            rewritten=rewritten,
            per_turn_min_ratio=per_turn_min_ratio,
            per_turn_max_ratio=per_turn_max_ratio,
        )

        # 再做全局长度硬检查，避免整体偏移过大
        ok_global, reason_global = validate_rewrite_lengths(
            original=history,
            rewritten=merged,
            global_min_ratio=global_min_ratio,
            global_max_ratio=global_max_ratio,
            per_turn_min_ratio=0.01,
            per_turn_max_ratio=100.0,
        )
        if ok_global:
            changed = 0
            for o, n in zip(history, merged):
                if o.get("role") in ("assistant", "user"):
                    o_txt = str(o.get("content", "") or "")
                    n_txt = str(n.get("content", "") or "")
                    if n_txt != o_txt:
                        changed += 1
                        o["content"] = n_txt
            stats["rewritten_turns"] = changed
            stats["fallback_kept"] = max(0, stats["turns"] - changed)
            stats["validation"] = f"{mreason};global_ok;invalid_turns={mstats['invalid_turns']}"
        else:
            stats["fallback_kept"] = stats["turns"]
            stats["validation"] = f"{mreason};global_fail:{reason_global}"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-based surface rewrite for CBT dataset JSON files.")
    parser.add_argument(
        "--rewrite-config",
        type=str,
        default="framework/rewrite.yaml",
        help="Rewrite YAML path.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Config YAML path (uses llm section).",
    )
    parser.add_argument(
        "--input-root",
        type=str,
        default="runs/generation/datasets",
        help="Root of source dataset files.",
    )
    parser.add_argument(
        "--glob-pattern",
        type=str,
        default="*/*/session*.json",
        help="Glob pattern under input-root.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="runs/datasets_rewrite",
        help="Root of rewritten output files.",
    )
    parser.add_argument(
        "--global-min-ratio",
        type=float,
        default=0.85,
        help="Global total length min ratio after rewrite.",
    )
    parser.add_argument(
        "--global-max-ratio",
        type=float,
        default=1.20,
        help="Global total length max ratio after rewrite.",
    )
    parser.add_argument(
        "--per-turn-min-ratio",
        type=float,
        default=0.70,
        help="Per-turn length min ratio after rewrite.",
    )
    parser.add_argument(
        "--per-turn-max-ratio",
        type=float,
        default=1.35,
        help="Per-turn length max ratio after rewrite.",
    )
    args = parser.parse_args()

    rw = load_rewrite_settings(args.rewrite_config)
    llm_cfg_path = args.config or str(rw.get("llm_config_path", "framework/config.yaml"))
    input_root = str(rw.get("input_root", args.input_root))
    glob_pattern = str(rw.get("glob_pattern", args.glob_pattern))
    output_root = str(rw.get("output_root", args.output_root))
    global_min_ratio = float(rw.get("global_min_ratio", args.global_min_ratio))
    global_max_ratio = float(rw.get("global_max_ratio", args.global_max_ratio))
    per_turn_min_ratio = float(rw.get("per_turn_min_ratio", args.per_turn_min_ratio))
    per_turn_max_ratio = float(rw.get("per_turn_max_ratio", args.per_turn_max_ratio))
    scope_style = _to_int_or_none(rw.get("style"))
    scope_start = _to_int_or_none(rw.get("start_client_index"))
    scope_end = _to_int_or_none(rw.get("end_client_index"))
    scope_sessions = _parse_session_list(rw.get("current_session", []))

    # 优先使用 rewrite.yaml 内的 llm 配置；若缺失则回退到 llm_config_path
    if isinstance(rw.get("llm"), dict):
        cfg = {"llm": rw.get("llm")}
    else:
        cfg = load_config(llm_cfg_path)
    setup_llm_from_config(cfg)

    full_pattern = os.path.join(input_root, glob_pattern)
    files = sorted(glob.glob(full_pattern))
    files = filter_files_by_scope(
        files=files,
        input_root=input_root,
        style_id=scope_style,
        start_client_index=scope_start,
        end_client_index=scope_end,
        current_session=scope_sessions,
    )
    if not files:
        print(f"[WARN] no files matched after scope filter: pattern={full_pattern}")
        print(
            f"[SCOPE] style={scope_style}, start_client_index={scope_start}, "
            f"end_client_index={scope_end}, current_session={scope_sessions}"
        )
        return
    print(
        f"[SCOPE] style={scope_style}, start_client_index={scope_start}, "
        f"end_client_index={scope_end}, current_session={scope_sessions}, files={len(files)}"
    )

    total = {
        "files": 0,
        "turns": 0,
        "rewritten_turns": 0,
        "fallback_kept": 0,
    }
    for in_path in files:
        out_path = map_output_path(in_path, input_root, output_root)
        st = rewrite_file(
            in_path=in_path,
            out_path=out_path,
            global_min_ratio=global_min_ratio,
            global_max_ratio=global_max_ratio,
            per_turn_min_ratio=per_turn_min_ratio,
            per_turn_max_ratio=per_turn_max_ratio,
        )
        total["files"] += 1
        total["turns"] += st["turns"]
        total["rewritten_turns"] += st["rewritten_turns"]
        total["fallback_kept"] += st["fallback_kept"]
        print(
            f"[OK] {in_path} -> {out_path} | rewritten={st['rewritten_turns']}/{st['turns']} "
            f"| validation={st['validation']}"
        )

    ratio = (total["rewritten_turns"] / total["turns"] * 100.0) if total["turns"] else 0.0
    print("\n=== Summary ===")
    print(json.dumps(total, ensure_ascii=False, indent=2))
    print(f"rewrite_ratio={ratio:.2f}%")


if __name__ == "__main__":
    main()
