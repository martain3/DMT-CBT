#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

SessionKey = Tuple[str, str, int]  # (style_id, client_id, session_num)
META_KEYS = {"index", "style_id", "client_id", "session_num", "path"}
ASSISTANT_MAX_CHARS = 120


def find_session_files(train_root: Path) -> Dict[SessionKey, Path]:
    sessions: Dict[SessionKey, Path] = {}
    for p in train_root.glob("*/*/session*.jsonl"):
        if not p.is_file():
            continue
        try:
            style_id = p.parent.parent.name
            client_id = p.parent.name
            session_num = int(p.stem.replace("session", ""))
        except Exception:
            continue
        sessions[(style_id, client_id, session_num)] = p
    return sessions


def find_session_json_files(root: Path) -> Dict[SessionKey, Path]:
    sessions: Dict[SessionKey, Path] = {}
    for p in root.glob("*/*/session*.json"):
        if not p.is_file():
            continue
        try:
            style_id = p.parent.parent.name
            client_id = p.parent.name
            session_num = int(p.stem.replace("session", ""))
        except Exception:
            continue
        sessions[(style_id, client_id, session_num)] = p
    return sessions


def read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # JSON 损坏行按异常样本处理: 后续第2步会因有效行减少可能淘汰该session
                continue
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _extract_client_text(row: dict) -> str:
    if "client_text" in row:
        return str(row.get("client_text", "")).strip()
    client_obj = row.get("client")
    if isinstance(client_obj, dict):
        return str(client_obj.get("text", "")).strip()
    return ""


def _extract_client_act(row: dict) -> str:
    if "client_act" in row:
        return str(row.get("client_act", "")).strip()
    client_obj = row.get("client")
    if isinstance(client_obj, dict):
        return str(client_obj.get("act", "")).strip()
    return ""


def _extract_therapist_text(row: dict) -> str:
    if "therapist_text" in row:
        return str(row.get("therapist_text", "")).strip()
    therapist_obj = row.get("therapist")
    if isinstance(therapist_obj, dict):
        return str(therapist_obj.get("text", "")).strip()
    return ""


def _extract_strategy_payload(row: dict) -> dict:
    strategy = row.get("strategy")
    if not isinstance(strategy, dict):
        return {}
    # process 数据: strategy 直接是抽取结果字典
    if "parsed" not in strategy:
        return strategy
    # train_base 数据: strategy.parsed 才是结构化结果
    parsed = strategy.get("parsed")
    if isinstance(parsed, dict):
        return parsed
    return {}


def is_bad_row(row: dict) -> bool:
    client_text = _extract_client_text(row)
    therapist_text = _extract_therapist_text(row)
    client_act = _extract_client_act(row)
    strategy_payload = _extract_strategy_payload(row)

    if client_text in {"", "{}", "null", "None"}:
        return True
    if therapist_text in {"", "{}", "null", "None"}:
        return True
    if client_act == "":
        return True
    if len(strategy_payload) == 0:
        return True
    return False


def to_float(x) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def collect_low_score_sessions(ctrs_root: Path, threshold: float) -> Set[SessionKey]:
    low_sessions: Set[SessionKey] = set()

    for p in ctrs_root.glob("**/*.json"):
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue

        if isinstance(data, dict):
            rows = [data]
        elif isinstance(data, list):
            rows = [x for x in data if isinstance(x, dict)]
        else:
            continue

        for row in rows:
            style = row.get("style_id")
            client = row.get("client_id")
            sess = row.get("session_num")
            if style is None or client is None or sess is None:
                continue
            try:
                key: SessionKey = (str(style), str(client), int(sess))
            except Exception:
                continue

            for k, v in row.items():
                if k in META_KEYS:
                    continue
                score = to_float(v)
                if score is None:
                    continue
                if score < threshold:
                    low_sessions.add(key)
                    break

    return low_sessions


def filter_jsonl_sessions(
    source_root: Path,
    output_root: Path,
    low_score_sessions: Set[SessionKey],
    max_turns: int,
    ctrs_threshold: float,
    tag: str,
) -> None:
    session_files = find_session_files(source_root)
    total_sessions = len(session_files)
    if total_sessions == 0:
        print(f"[{tag}] [错误] 未找到 session 文件: {source_root}")
        return

    # Step 1: 剔除 >= max_turns
    step1_keep: Set[SessionKey] = set()
    rows_cache: Dict[SessionKey, List[dict]] = {}
    for key, fp in session_files.items():
        rows = read_jsonl(fp)
        rows_cache[key] = rows
        if len(rows) <= max_turns:
            step1_keep.add(key)
    print(f"[{tag}] [Step1] 轮数 <= {max_turns}: {len(step1_keep)}/{total_sessions}")

    # Step 2: 行级异常过滤
    step2_keep: Set[SessionKey] = set()
    filtered_rows: Dict[SessionKey, List[dict]] = {}
    for key in step1_keep:
        rows = rows_cache.get(key, [])
        kept = [r for r in rows if not is_bad_row(r)]
        if kept:
            step2_keep.add(key)
            filtered_rows[key] = kept
    print(f"[{tag}] [Step2] 异常样本行过滤后 session: {len(step2_keep)}/{total_sessions}")

    # Step 2.5: assistant 超长过滤（去中文标点后）
    step25_keep: Set[SessionKey] = set()
    dropped_long_assistant = 0
    for key in step2_keep:
        rows = filtered_rows.get(key, [])
        if has_long_assistant_reply_jsonl(rows, ASSISTANT_MAX_CHARS):
            dropped_long_assistant += 1
            continue
        step25_keep.add(key)
    print(
        f"[{tag}] [Step2.5] assistant>{ASSISTANT_MAX_CHARS}字(去中文标点后)保留: "
        f"{len(step25_keep)}/{total_sessions} (drop={dropped_long_assistant})"
    )

    # Step 3: CTRS 过滤
    step3_keep = {k for k in step25_keep if k not in low_score_sessions}
    print(f"[{tag}] [Step3] CTRS>={ctrs_threshold} 保留 session: {len(step3_keep)}/{total_sessions}")

    if output_root.exists():
        for old in output_root.glob("**/session*.jsonl"):
            old.unlink(missing_ok=True)
    for style, client, sess in sorted(step3_keep, key=lambda x: (int(x[0]), int(x[1]), x[2])):
        out_fp = output_root / style / client / f"session{sess}.jsonl"
        write_jsonl(out_fp, filtered_rows[(style, client, sess)])
    print(f"[{tag}] [完成] 输出目录: {output_root}")
    print(f"[{tag}] [完成] 最终保留 session: {len(step3_keep)}/{total_sessions}")


def is_bad_dataset_item(item: dict) -> bool:
    if not isinstance(item, dict):
        return True
    role = str(item.get("role", "")).strip()
    content = str(item.get("content", "")).strip()
    if role not in {"assistant", "user"}:
        return True
    if content in {"", "{}", "null", "None"}:
        return True
    if role == "user":
        act = str(item.get("patient_emotion_action", "")).strip()
        if act in {"", "{}", "null", "None"}:
            return True
    if role == "assistant":
        # tool_use 必须有，值允许为 "null"
        if "tool_use" not in item:
            return True
    return False


def is_bad_dataset_item_simple(item: dict) -> bool:
    if not isinstance(item, dict):
        return True
    content = str(item.get("content", "")).strip()
    if content in {"", "{}", "null", "None"}:
        return True
    if str(item.get("role", "")).strip() == "user":
        pea = str(item.get("patient_emotion_action", "")).strip()
        if pea in {"", "{}", "null", "None"}:
            return True
    return False


CN_PUNCT_RE = re.compile(
    r"[，。！？；：、“”‘’（）《》〈〉【】『』「」〔〕…—～·！￥（）【】、；：，。《》？\s]"
)


def count_chars_wo_cn_punct(text: str) -> int:
    text = text or ""
    cleaned = CN_PUNCT_RE.sub("", text)
    return len(cleaned)


def has_long_assistant_reply(turns: List[dict], max_chars_wo_punct: int) -> bool:
    for item in turns:
        if not isinstance(item, dict):
            continue
        if item.get("role") != "assistant":
            continue
        text = str(item.get("content", "")).strip()
        if count_chars_wo_cn_punct(text) > max_chars_wo_punct:
            return True
    return False


def has_long_assistant_reply_jsonl(rows: List[dict], max_chars_wo_punct: int) -> bool:
    for row in rows:
        text = _extract_therapist_text(row)
        if text and count_chars_wo_cn_punct(text) > max_chars_wo_punct:
            return True
    return False


def dataset_round_count(turns: List[dict]) -> int:
    user_n = sum(1 for t in turns if isinstance(t, dict) and t.get("role") == "user")
    assistant_n = sum(1 for t in turns if isinstance(t, dict) and t.get("role") == "assistant")
    return min(user_n, assistant_n)


def filter_datasets_compair(
    source_root: Path,
    output_root: Path,
    low_score_sessions: Set[SessionKey],
    max_turns: int,
    ctrs_threshold: float,
) -> None:
    session_files = find_session_json_files(source_root)
    total_sessions = len(session_files)
    if total_sessions == 0:
        print(f"[datasets_compair] [错误] 未找到 session 文件: {source_root}")
        return

    # Step 1: 剔除 >= max_turns
    step1_keep: Set[SessionKey] = set()
    data_cache: Dict[SessionKey, List[dict]] = {}
    for key, fp in session_files.items():
        data = read_json(fp)
        if not isinstance(data, list):
            continue
        data_cache[key] = data
        if dataset_round_count(data) <= max_turns:
            step1_keep.add(key)
    print(
        f"[datasets_compair] [Step1] 轮数 <= {max_turns}: "
        f"{len(step1_keep)}/{total_sessions}"
    )

    # Step 2: 行级过滤 + 会话结构校验
    step2_keep: Set[SessionKey] = set()
    filtered_data: Dict[SessionKey, List[dict]] = {}
    for key in step1_keep:
        turns = data_cache.get(key, [])
        kept = [x for x in turns if not is_bad_dataset_item(x)]
        roles = {x.get("role") for x in kept if isinstance(x, dict)}
        if len(kept) >= 2 and {"assistant", "user"}.issubset(roles):
            step2_keep.add(key)
            filtered_data[key] = kept
    print(f"[datasets_compair] [Step2] 异常样本行过滤后 session: {len(step2_keep)}/{total_sessions}")

    # Step 2.5: assistant 超长过滤（去中文标点后）
    step25_keep: Set[SessionKey] = set()
    dropped_long_assistant = 0
    for key in step2_keep:
        turns = filtered_data.get(key, [])
        if has_long_assistant_reply(turns, ASSISTANT_MAX_CHARS):
            dropped_long_assistant += 1
            continue
        step25_keep.add(key)
    print(
        f"[datasets_compair] [Step2.5] assistant>{ASSISTANT_MAX_CHARS}字(去中文标点后)保留: "
        f"{len(step25_keep)}/{total_sessions} (drop={dropped_long_assistant})"
    )

    # Step 3: CTRS 过滤
    step3_keep = {k for k in step25_keep if k not in low_score_sessions}
    print(
        f"[datasets_compair] [Step3] CTRS>={ctrs_threshold} 保留 session: "
        f"{len(step3_keep)}/{total_sessions}"
    )

    if output_root.exists():
        for old in output_root.glob("**/session*.json"):
            old.unlink(missing_ok=True)
    for style, client, sess in sorted(step3_keep, key=lambda x: (int(x[0]), int(x[1]), x[2])):
        out_fp = output_root / style / client / f"session{sess}.json"
        write_json(out_fp, filtered_data[(style, client, sess)])
    print(f"[datasets_compair] [完成] 输出目录: {output_root}")
    print(f"[datasets_compair] [完成] 最终保留 session: {len(step3_keep)}/{total_sessions}")


def filter_datasets_compair_simple(
    source_root: Path,
    output_root: Path,
    assistant_max_chars: int = 130,
) -> None:
    session_files = find_session_json_files(source_root)
    total_sessions = len(session_files)
    if total_sessions == 0:
        print(f"[datasets_compair_simple] [错误] 未找到 session 文件: {source_root}")
        return

    kept_sessions = 0
    dropped_by_assistant_len = 0
    if output_root.exists():
        for old in output_root.glob("**/session*.json"):
            old.unlink(missing_ok=True)

    for key, fp in session_files.items():
        data = read_json(fp)
        if not isinstance(data, list):
            continue
        kept = [x for x in data if not is_bad_dataset_item_simple(x)]
        if not kept:
            continue
        if has_long_assistant_reply(kept, assistant_max_chars):
            dropped_by_assistant_len += 1
            continue

        style, client, sess = key
        out_fp = output_root / style / client / f"session{sess}.json"
        write_json(out_fp, kept)
        kept_sessions += 1

    print(f"[datasets_compair_simple] [完成] 输出目录: {output_root}")
    print(f"[datasets_compair_simple] [完成] 保留 session: {kept_sessions}/{total_sessions}")
    print(
        "[datasets_compair_simple] [统计] 因 assistant 超长剔除: "
        f"{dropped_by_assistant_len} (阈值={assistant_max_chars}, 去中文标点后计数)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="过滤 train_base / process / datasets_compair")
    parser.add_argument(
        "--train-root",
        type=Path,
        default=Path("runs/generation/trajectories"),
        help="原始 train_base 根目录",
    )
    parser.add_argument(
        "--ctrs-root",
        type=Path,
        default=Path("runs/ctrs"),
        help="CTRS 评估结果目录",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/trajectories_filtered"),
        help="过滤后的输出目录",
    )
    parser.add_argument(
        "--process-root",
        type=Path,
        default=Path("runs/generation/process"),
        help="process 源目录",
    )
    parser.add_argument(
        "--process-output-root",
        type=Path,
        default=Path("runs/filtered_process"),
        help="process 过滤输出目录",
    )
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=Path("runs/dialogues"),
        help="datasets_compair 源目录",
    )
    parser.add_argument(
        "--datasets-output-root",
        type=Path,
        default=Path("runs/dialogues_filtered"),
        help="datasets_compair 过滤输出目录",
    )
    parser.add_argument("--max-turns", type=int, default=30, help="session 最大轮数(保留<=该值)")
    parser.add_argument("--ctrs-threshold", type=float, default=4.0, help="CTRS 分数阈值")
    args = parser.parse_args()

    low_score_sessions = collect_low_score_sessions(args.ctrs_root, args.ctrs_threshold)
    print(f"[CTRS] 低于阈值({args.ctrs_threshold})的 session 数: {len(low_score_sessions)}")
    filter_jsonl_sessions(
        source_root=args.train_root,
        output_root=args.output_root,
        low_score_sessions=low_score_sessions,
        max_turns=args.max_turns,
        ctrs_threshold=args.ctrs_threshold,
        tag="train_base",
    )
    filter_jsonl_sessions(
        source_root=args.process_root,
        output_root=args.process_output_root,
        low_score_sessions=low_score_sessions,
        max_turns=args.max_turns,
        ctrs_threshold=args.ctrs_threshold,
        tag="process",
    )
    filter_datasets_compair(
        source_root=args.datasets_root,
        output_root=args.datasets_output_root,
        low_score_sessions=low_score_sessions,
        max_turns=args.max_turns,
        ctrs_threshold=args.ctrs_threshold,
    )


if __name__ == "__main__":
    main()
