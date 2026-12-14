import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

TOTAL_ITEM_N = 12
TASK_ITEM_N = 4
GOAL_ITEM_N = 4
BOND_ITEM_N = 4
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EVAL_CONFIG_PATH = BASE_DIR / "wai_eval_config.yaml"


def _safe_float(v) -> Optional[float]:
    try:
        return float(v)
    except Exception:
        return None


def _init_bucket() -> Dict:
    return {
        "count": 0,
        "valid_total_count": 0,
        "valid_task_count": 0,
        "valid_goal_count": 0,
        "valid_bond_count": 0,
        "sum_total": 0,
        "sum_task": 0,
        "sum_goal": 0,
        "sum_bond": 0,
    }


def _merge(bucket: Dict, wai: Dict):
    bucket["count"] += 1

    total = _safe_float(wai.get("total_sum"))
    if total is not None:
        bucket["valid_total_count"] += 1
        bucket["sum_total"] += int(total)

    task = _safe_float(wai.get("task_sum"))
    if task is not None:
        bucket["valid_task_count"] += 1
        bucket["sum_task"] += int(task)

    goal = _safe_float(wai.get("goal_sum"))
    if goal is not None:
        bucket["valid_goal_count"] += 1
        bucket["sum_goal"] += int(goal)

    bond = _safe_float(wai.get("bond_sum"))
    if bond is not None:
        bucket["valid_bond_count"] += 1
        bucket["sum_bond"] += int(bond)


def _bucket_to_row(base: Dict, b: Dict) -> Dict:
    return {
        **base,
        "count": b["count"],
        "valid_total_count": b["valid_total_count"],
        "valid_task_count": b["valid_task_count"],
        "valid_goal_count": b["valid_goal_count"],
        "valid_bond_count": b["valid_bond_count"],
        "sum_total": b["sum_total"],
        "sum_task": b["sum_task"],
        "sum_goal": b["sum_goal"],
        "sum_bond": b["sum_bond"],
        "mean_total": (b["sum_total"] / b["valid_total_count"]) if b["valid_total_count"] > 0 else None,
        "mean_task": (b["sum_task"] / b["valid_task_count"]) if b["valid_task_count"] > 0 else None,
        "mean_goal": (b["sum_goal"] / b["valid_goal_count"]) if b["valid_goal_count"] > 0 else None,
        "mean_bond": (b["sum_bond"] / b["valid_bond_count"]) if b["valid_bond_count"] > 0 else None,
        # 额外口径：按题目数量归一化后的均值（sum / (样本数 * 题数)）
        "mean_total_per_item": (
            b["sum_total"] / (b["valid_total_count"] * TOTAL_ITEM_N)
            if b["valid_total_count"] > 0 else None
        ),
        "mean_task_per_item": (
            b["sum_task"] / (b["valid_task_count"] * TASK_ITEM_N)
            if b["valid_task_count"] > 0 else None
        ),
        "mean_goal_per_item": (
            b["sum_goal"] / (b["valid_goal_count"] * GOAL_ITEM_N)
            if b["valid_goal_count"] > 0 else None
        ),
        "mean_bond_per_item": (
            b["sum_bond"] / (b["valid_bond_count"] * BOND_ITEM_N)
            if b["valid_bond_count"] > 0 else None
        ),
    }


def _sort_mixed_value(v):
    sv = str(v)
    return (0, int(sv)) if sv.isdigit() else (1, sv)


def _build_overall_row(file_rows: List[Dict]) -> Dict:
    bucket = _init_bucket()
    for row in file_rows:
        wai = {
            "total_sum": row.get("total_sum"),
            "task_sum": row.get("task_sum"),
            "goal_sum": row.get("goal_sum"),
            "bond_sum": row.get("bond_sum"),
        }
        _merge(bucket, wai)
    return _bucket_to_row({"scope": "overall"}, bucket)


def _iter_items(fp: Path) -> List[Dict]:
    if fp.name == "summary.json":
        return []
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        if isinstance(data.get("results"), list):
            return [x for x in data.get("results", []) if isinstance(x, dict)]
        return [data]
    return []


def _load_eval_config(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def summarize(results_root: Path) -> Dict:
    # 结构: results/WAI/{style}/{session}/{client}.json
    files = sorted(results_root.glob("WAI/*/*/*.json"))

    by_style: Dict[str, Dict] = {}
    by_session: Dict[str, Dict] = {}
    by_client: Dict[str, Dict] = {}
    by_style_session: Dict[Tuple[str, str], Dict] = {}
    by_style_session_client: Dict[Tuple[str, str, str], Dict] = {}
    file_rows = []

    for fp in files:
        parts = fp.relative_to(results_root).parts
        if len(parts) != 4:
            continue
        _, style_id, session_num, client_file = parts
        client_id = client_file.rsplit(".", 1)[0]

        for item in _iter_items(fp):
            wai = item.get("wai", {}) if isinstance(item, dict) else {}
            if not isinstance(wai, dict):
                continue

            row = {
                "path": str(fp),
                "style_id": style_id,
                "session_num": session_num,
                "client_id": client_id,
                "total_sum": _safe_float(wai.get("total_sum")),
                "task_sum": _safe_float(wai.get("task_sum")),
                "goal_sum": _safe_float(wai.get("goal_sum")),
                "bond_sum": _safe_float(wai.get("bond_sum")),
            }
            file_rows.append(row)

            b1 = by_style.setdefault(style_id, _init_bucket())
            _merge(b1, wai)

            b_session = by_session.setdefault(session_num, _init_bucket())
            _merge(b_session, wai)

            b_client = by_client.setdefault(client_id, _init_bucket())
            _merge(b_client, wai)

            key = (style_id, session_num)
            b2 = by_style_session.setdefault(key, _init_bucket())
            _merge(b2, wai)

            key3 = (style_id, session_num, client_id)
            b3 = by_style_session_client.setdefault(key3, _init_bucket())
            _merge(b3, wai)

    by_style_rows = [
        _bucket_to_row({"style_id": s}, b)
        for s, b in sorted(by_style.items(), key=lambda x: _sort_mixed_value(x[0]))
    ]

    by_session_rows = [
        _bucket_to_row({"session_num": sess}, b)
        for sess, b in sorted(
            by_session.items(),
            key=lambda x: _sort_mixed_value(x[0]),
        )
    ]

    by_style_session_rows = [
        _bucket_to_row({"style_id": s, "session_num": sess}, b)
        for (s, sess), b in sorted(
            by_style_session.items(),
            key=lambda x: (
                _sort_mixed_value(x[0][0]),
                _sort_mixed_value(x[0][1]),
            ),
        )
    ]

    by_client_rows = [
        _bucket_to_row({"client_id": c}, b)
        for c, b in sorted(
            by_client.items(),
            key=lambda x: _sort_mixed_value(x[0]),
        )
    ]

    by_style_session_client_rows = [
        _bucket_to_row({"style_id": s, "session_num": sess, "client_id": c}, b)
        for (s, sess, c), b in sorted(
            by_style_session_client.items(),
            key=lambda x: (
                _sort_mixed_value(x[0][0]),
                _sort_mixed_value(x[0][1]),
                _sort_mixed_value(x[0][2]),
            ),
        )
    ]

    overall = _build_overall_row(file_rows)

    return {
        "total_files": len(files),
        "total_rows": len(file_rows),
        "overall": overall,
        "file_rows": file_rows,
        "by_style": by_style_rows,
        "by_session": by_session_rows,
        "by_client": by_client_rows,
        "by_style_session": by_style_session_rows,
        "by_style_session_client": by_style_session_client_rows,
    }


def main():
    parser = argparse.ArgumentParser(description="WAI results 统计")
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_EVAL_CONFIG_PATH),
        help="WAI 评估配置文件路径；默认读取同目录 wai_eval_config.yaml",
    )
    parser.add_argument(
        "--results-root",
        type=str,
        default=None,
        help="评估结果根目录",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="汇总输出 JSON 路径",
    )
    args = parser.parse_args()

    cfg = _load_eval_config(Path(args.config).resolve())
    configured_output_dir = str(cfg.get("output_dir", "")).strip()
    results_root = args.results_root or configured_output_dir or str(BASE_DIR / "results")
    output_path = args.output or str(Path(results_root) / "summary_stats.json")

    root = Path(results_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"results_root 不存在: {root}")
    print("[WAI统计配置]")
    print(f"- config_path: {Path(args.config).resolve()}")
    print(f"- results_root: {root}")
    print(f"- output_path: {Path(output_path).resolve()}")

    payload = summarize(root)
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    by_style = out.with_name("summary_by_style.json")
    by_style.write_text(
        json.dumps({"by_style": payload.get("by_style", [])}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    by_session = out.with_name("summary_by_session.json")
    by_session.write_text(
        json.dumps({"by_session": payload.get("by_session", [])}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    by_ss = out.with_name("summary_by_style_session.json")
    by_ss.write_text(
        json.dumps({"by_style_session": payload.get("by_style_session", [])}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    by_ssc = out.with_name("summary_by_style_session_client.json")
    by_ssc.write_text(
        json.dumps(
            {"by_style_session_client": payload.get("by_style_session_client", [])},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    by_client = out.with_name("summary_by_client.json")
    by_client.write_text(
        json.dumps({"by_client": payload.get("by_client", [])}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    overall = payload.get("overall", {})
    print(f"[统计完成] files={payload.get('total_files')} rows={payload.get('total_rows')}")
    print(
        "[总体均值] "
        f"total_mean={overall.get('mean_total')} | "
        f"task_mean={overall.get('mean_task')} | "
        f"goal_mean={overall.get('mean_goal')} | "
        f"bond_mean={overall.get('mean_bond')} | "
        f"task_mean_per_item={overall.get('mean_task_per_item')} | "
        f"goal_mean_per_item={overall.get('mean_goal_per_item')} | "
        f"bond_mean_per_item={overall.get('mean_bond_per_item')}"
    )
    print("\n[按style统计] (三指标平均)")
    for row in payload.get("by_style", []):
        print(
            f"- style={row.get('style_id')} | count={row.get('count')} | "
            f"task_mean={row.get('mean_task')} | "
            f"goal_mean={row.get('mean_goal')} | "
            f"bond_mean={row.get('mean_bond')} | "
            f"task_mean_per_item={row.get('mean_task_per_item')} | "
            f"goal_mean_per_item={row.get('mean_goal_per_item')} | "
            f"bond_mean_per_item={row.get('mean_bond_per_item')}"
        )
    print("\n[按session统计] (三指标平均)")
    for row in payload.get("by_session", []):
        print(
            f"- session={row.get('session_num')} | count={row.get('count')} | "
            f"task_mean={row.get('mean_task')} | "
            f"goal_mean={row.get('mean_goal')} | "
            f"bond_mean={row.get('mean_bond')} | "
            f"task_mean_per_item={row.get('mean_task_per_item')} | "
            f"goal_mean_per_item={row.get('mean_goal_per_item')} | "
            f"bond_mean_per_item={row.get('mean_bond_per_item')}"
        )
    print("\n[按client统计] (sum + mean)")
    for row in payload.get("by_client", []):
        print(
            f"- client={row.get('client_id')} | count={row.get('count')} | "
            f"total_sum={row.get('sum_total')} | total_mean={row.get('mean_total')} | "
            f"task_sum={row.get('sum_task')} | task_mean={row.get('mean_task')} | "
            f"goal_sum={row.get('sum_goal')} | goal_mean={row.get('mean_goal')} | "
            f"bond_sum={row.get('sum_bond')} | bond_mean={row.get('mean_bond')} | "
            f"total_mean_per_item={row.get('mean_total_per_item')}"
        )
    print(f"[已写入] {out}")
    print(f"[已写入] {by_style}")
    print(f"[已写入] {by_session}")
    print(f"[已写入] {by_client}")
    print(f"[已写入] {by_ss}")
    print(f"[已写入] {by_ssc}")


if __name__ == "__main__":
    main()
