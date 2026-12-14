#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_RESULTS_ROOT = "runs/system"
DEFAULT_OUTPUT = "runs/system/summary_stats.json"
COUNT_LIKE_KEYS = {
    "evaluated_rows",
    "evaluated_sessions",
    "generated_rows",
    "aligned_turns",
    "turns",
    "count",
}


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_mean(values):
    nums = [float(v) for v in values if isinstance(v, (int, float))]
    if not nums:
        return None
    return sum(nums) / len(nums)


def safe_sum(values):
    nums = [float(v) for v in values if isinstance(v, (int, float))]
    if not nums:
        return None
    return sum(nums)


def flatten_metrics(prefix, obj, out):
    if not isinstance(obj, dict):
        return
    for key, value in obj.items():
        name = f"{prefix}.{key}" if prefix else key
        if key in {"agent", "style_id", "client_id", "session_num", "turns", "count"}:
            continue
        if isinstance(value, dict):
            flatten_metrics(name, value, out)
        elif isinstance(value, (int, float)):
            out[name] = float(value)


def flatten_string_metrics(prefix, obj, out):
    if not isinstance(obj, dict):
        return
    for key, value in obj.items():
        name = f"{prefix}.{key}" if prefix else key
        if key in {"agent", "style_id", "client_id", "session_num", "turns", "count"}:
            continue
        if isinstance(value, dict):
            flatten_string_metrics(name, value, out)
        elif isinstance(value, str):
            out[name] = value


def is_count_like(metric_name: str):
    tail = metric_name.split(".")[-1]
    return tail in COUNT_LIKE_KEYS


def aggregate_rows(rows):
    metric_map = defaultdict(list)
    string_metric_map = defaultdict(list)
    for row in rows:
        flat = {}
        flat_str = {}
        flatten_metrics("", row, flat)
        flatten_string_metrics("", row, flat_str)
        for key, value in flat.items():
            metric_map[key].append(value)
        for key, value in flat_str.items():
            string_metric_map[key].append(value)
    metrics = {}
    for key, vals in sorted(metric_map.items()):
        if is_count_like(key):
            metrics[key] = {
                "sum": safe_sum(vals),
                "mean": safe_mean(vals),
            }
        else:
            metrics[key] = safe_mean(vals)
    backends = {}
    for key, vals in sorted(string_metric_map.items()):
        uniq = sorted({str(v) for v in vals if str(v).strip()})
        if uniq:
            backends[key] = uniq
    return {
        "count": len(rows),
        "metrics": metrics,
        "string_metrics": backends,
    }


def parse_result_filename(path: Path):
    stem = path.stem
    prefixes = ["strategy_lora_", "tool_lora_", "homework_lora_"]
    agent = None
    rest = None
    for prefix in prefixes:
        if stem.startswith(prefix):
            agent = prefix[:-1]
            rest = stem[len(prefix):]
            break
    if agent is None or rest is None:
        return None

    if "_style" in stem:
        # not expected, keep fallback
        pass

    if not rest.startswith("style") or "_client" not in rest:
        return None
    style_part, client_part = rest.split("_client", 1)
    style = style_part.replace("style", "", 1)
    client = client_part
    try:
        style_id = int(style)
        client_id = int(client)
    except ValueError:
        return None
    return {"agent": agent, "style_id": style_id, "client_id": client_id}


def main():
    parser = argparse.ArgumentParser(description="Aggregate system_eval results into summary statistics.")
    parser.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    root = Path(args.results_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"results_root 不存在: {root}")

    files = sorted(root.glob("*_lora_style*_client*.json"))
    files = [p for p in files if p.name != "batch_eval_summary.json"]
    if not files:
        raise RuntimeError(f"未找到可汇总的结果文件: {root}")

    overall_rows = []
    by_agent_rows = defaultdict(list)
    by_session_rows = defaultdict(list)
    by_agent_session_rows = defaultdict(list)
    parsed_files = []

    for path in files:
        meta = parse_result_filename(path)
        if meta is None:
            continue
        data = load_json(path)
        metrics = data.get("metrics", {}) or {}
        if not isinstance(metrics, dict):
            continue

        row = {
            "agent": meta["agent"],
            "style_id": meta["style_id"],
            "client_id": meta["client_id"],
        }
        row.update(metrics)
        overall_rows.append(row)
        by_agent_rows[meta["agent"]].append(row)
        parsed_files.append(str(path))

        by_session = data.get("by_session", {}) or {}
        if isinstance(by_session, dict):
            for session_num, session_payload in by_session.items():
                if not isinstance(session_payload, dict):
                    continue
                srow = {
                    "agent": meta["agent"],
                    "style_id": meta["style_id"],
                    "client_id": meta["client_id"],
                    "session_num": str(session_num),
                }
                srow.update(session_payload)
                by_session_rows[str(session_num)].append(srow)
                by_agent_session_rows[(meta["agent"], str(session_num))].append(srow)

    payload = {
        "results_root": str(root),
        "file_count": len(parsed_files),
        "files": parsed_files,
        "overall": aggregate_rows(overall_rows),
        "by_agent": {},
        "by_session": {},
        "by_agent_session": {},
    }

    for agent, rows in sorted(by_agent_rows.items()):
        payload["by_agent"][agent] = aggregate_rows(rows)

    for session_num, rows in sorted(by_session_rows.items(), key=lambda x: int(x[0])):
        payload["by_session"][session_num] = aggregate_rows(rows)

    for (agent, session_num), rows in sorted(by_agent_session_rows.items(), key=lambda x: (x[0][0], int(x[0][1]))):
        payload["by_agent_session"][f"{agent}__session_{session_num}"] = aggregate_rows(rows)

    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    by_agent_path = out.with_name("summary_by_agent.json")
    by_agent_path.write_text(
        json.dumps({"by_agent": payload["by_agent"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    by_session_path = out.with_name("summary_by_session.json")
    by_session_path.write_text(
        json.dumps({"by_session": payload["by_session"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    by_agent_session_path = out.with_name("summary_by_agent_session.json")
    by_agent_session_path.write_text(
        json.dumps({"by_agent_session": payload["by_agent_session"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[统计配置] results_root={root}")
    print(f"[统计配置] output={out}")
    print(f"[统计完成] files={len(parsed_files)} rows={len(overall_rows)}")
    print("[总体均值]")
    for key, value in payload["overall"]["metrics"].items():
        print(f"- {key}: {value}")
    if payload["overall"].get("string_metrics"):
        print("[字符串指标汇总]")
        for key, value in payload["overall"]["string_metrics"].items():
            print(f"- {key}: {value}")
    print(f"[已写入] {out}")


if __name__ == "__main__":
    main()
