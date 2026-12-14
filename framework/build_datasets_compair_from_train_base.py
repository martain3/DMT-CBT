#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


DEFAULT_TRAIN_BASE_DIR = Path("runs/generation/trajectories")
DEFAULT_TOOL_LIBRARY_PATH = Path("data/Toollib/cbt_tool_library.json")
DEFAULT_OUTPUT_DIR = Path("runs/dialogues")


def _safe_int(v, default=0):
    try:
        return int(v)
    except Exception:
        return default


def _norm_tool_id(v) -> str:
    s = str(v or "").strip()
    if not s:
        return ""
    if s.isdigit():
        return str(int(s))
    m = re.match(r"^0*(\d+)$", s)
    if m:
        return str(int(m.group(1)))
    return s


def load_tool_desc_map(tool_library_path: Path) -> Dict[str, str]:
    if not tool_library_path.exists():
        return {}

    data = json.loads(tool_library_path.read_text(encoding="utf-8"))
    arr = data.get("tools", []) if isinstance(data, dict) else data
    if not isinstance(arr, list):
        return {}

    out: Dict[str, str] = {}
    for t in arr:
        if not isinstance(t, dict):
            continue
        tid_raw = t.get("tool_id", "")
        desc = str(t.get("description_and_trigger", "")).strip()
        if not desc:
            continue
        k = _norm_tool_id(tid_raw)
        if k:
            out[k] = desc
    return out


def iter_train_base_files(train_base_dir: Path) -> Iterable[Tuple[Path, str, str, str]]:
    # 结构约定：train_base/{style_id}/{client_id}/sessionX.jsonl
    for fp in sorted(train_base_dir.rglob("session*.jsonl")):
        try:
            style_id = fp.parent.parent.name
            client_id = fp.parent.name
            session_name = fp.stem  # sessionX
            yield fp, style_id, client_id, session_name
        except Exception:
            continue


def build_patient_emotion_action(client_obj: dict) -> str:
    if not isinstance(client_obj, dict):
        return ""
    emo = str(client_obj.get("emo", "") or "").strip()
    act = str(client_obj.get("act", "") or "").strip()
    if not emo and not act:
        return ""
    return f"情绪:{emo}, 动作:{act}"


def resolve_active_tool_desc(row: dict, tool_desc_map: Dict[str, str]) -> str:
    # 关键：使用 active_tool_before，表示 therapist 这句话生成时实际挂载的工具
    tool_obj = row.get("tool", {}) if isinstance(row, dict) else {}
    active_before = tool_obj.get("active_tool_before") if isinstance(tool_obj, dict) else None
    k = _norm_tool_id(active_before)
    if not k:
        return "null"
    return tool_desc_map.get(k, "null")


def convert_one_file(fp: Path, tool_desc_map: Dict[str, str]) -> List[dict]:
    out: List[dict] = []
    with fp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue

            therapist = row.get("therapist", {}) if isinstance(row, dict) else {}
            client = row.get("client", {}) if isinstance(row, dict) else {}
            therapist_text = str(therapist.get("text", "")).strip()
            client_text = str(client.get("text", "")).strip()

            # 每个 turn 固定输出 assistant -> user，且不打乱顺序
            if therapist_text:
                out.append(
                    {
                        "role": "assistant",
                        "tool_use": resolve_active_tool_desc(row, tool_desc_map),
                        "content": therapist_text,
                    }
                )
            if client_text:
                out.append(
                    {
                        "role": "user",
                        "patient_emotion_action": build_patient_emotion_action(client),
                        "content": client_text,
                    }
                )
    return out


def main():
    parser = argparse.ArgumentParser(
        description="从 train_base 提取对比评估数据，输出到 runs/dialogues"
    )
    parser.add_argument("--train-base-dir", type=str, default=str(DEFAULT_TRAIN_BASE_DIR))
    parser.add_argument("--tool-library", type=str, default=str(DEFAULT_TOOL_LIBRARY_PATH))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--style-id", type=str, default="", help="可选，仅处理指定 style_id")
    parser.add_argument("--start-client-id", type=int, default=-1, help="可选，client_id 下界（含）")
    parser.add_argument("--end-client-id", type=int, default=-1, help="可选，client_id 上界（含）")
    args = parser.parse_args()

    train_base_dir = Path(args.train_base_dir).resolve()
    tool_library_path = Path(args.tool_library).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not train_base_dir.exists():
        raise FileNotFoundError(f"train_base_dir 不存在: {train_base_dir}")

    tool_desc_map = load_tool_desc_map(tool_library_path)
    total_files = 0
    total_rows = 0

    for fp, style_id, client_id, session_name in iter_train_base_files(train_base_dir):
        if args.style_id and str(style_id) != str(args.style_id):
            continue

        cid_int = _safe_int(client_id, -1)
        if args.start_client_id >= 0 and cid_int >= 0 and cid_int < args.start_client_id:
            continue
        if args.end_client_id >= 0 and cid_int >= 0 and cid_int > args.end_client_id:
            continue

        rows = convert_one_file(fp, tool_desc_map)
        out_path = output_dir / str(style_id) / str(client_id) / f"{session_name}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

        total_files += 1
        total_rows += len(rows)
        print(f"[OK] {fp} -> {out_path} | rows={len(rows)}")

    print(f"\n[Done] files={total_files}, rows={total_rows}, output_dir={output_dir}")


if __name__ == "__main__":
    main()

