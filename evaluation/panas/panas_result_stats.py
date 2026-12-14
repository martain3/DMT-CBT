import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml


DEFAULT_EVAL_CONFIG_PATH = "evaluation/panas/panas_eval_config.yaml"


def _load_eval_config(path: str = DEFAULT_EVAL_CONFIG_PATH) -> Dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _safe_float(v) -> Optional[float]:
    try:
        return float(v)
    except Exception:
        return None


def _init_bucket() -> Dict:
    return {
        "count": 0,
        "valid_positive_sum_count": 0,
        "valid_negative_sum_count": 0,
        "valid_positive_mean_count": 0,
        "valid_negative_mean_count": 0,
        "valid_delta_positive_sum_count": 0,
        "valid_delta_negative_sum_count": 0,
        "valid_delta_positive_mean_count": 0,
        "valid_delta_negative_mean_count": 0,
        "sum_positive_sum": 0.0,
        "sum_negative_sum": 0.0,
        "sum_positive_mean": 0.0,
        "sum_negative_mean": 0.0,
        "sum_delta_positive_sum": 0.0,
        "sum_delta_negative_sum": 0.0,
        "sum_delta_positive_mean": 0.0,
        "sum_delta_negative_mean": 0.0,
    }


def _merge(bucket: Dict, panas: Dict, delta: Dict):
    bucket["count"] += 1

    for key in ["positive_sum", "negative_sum", "positive_mean", "negative_mean"]:
        value = _safe_float(panas.get(key))
        if value is None:
            continue
        bucket[f"valid_{key}_count"] += 1
        bucket[f"sum_{key}"] += value

    for key in ["positive_sum", "negative_sum", "positive_mean", "negative_mean"]:
        value = _safe_float(delta.get(key))
        if value is None:
            continue
        bucket[f"valid_delta_{key}_count"] += 1
        bucket[f"sum_delta_{key}"] += value


def _bucket_to_row(base: Dict, b: Dict) -> Dict:
    def _mean(sum_key: str, count_key: str):
        c = b.get(count_key, 0)
        return (b.get(sum_key, 0.0) / c) if c > 0 else None

    return {
        **base,
        "count": b["count"],
        "mean_positive_sum": _mean("sum_positive_sum", "valid_positive_sum_count"),
        "mean_negative_sum": _mean("sum_negative_sum", "valid_negative_sum_count"),
        "mean_positive_mean": _mean("sum_positive_mean", "valid_positive_mean_count"),
        "mean_negative_mean": _mean("sum_negative_mean", "valid_negative_mean_count"),
        "mean_delta_positive_sum": _mean("sum_delta_positive_sum", "valid_delta_positive_sum_count"),
        "mean_delta_negative_sum": _mean("sum_delta_negative_sum", "valid_delta_negative_sum_count"),
        "mean_delta_positive_mean": _mean("sum_delta_positive_mean", "valid_delta_positive_mean_count"),
        "mean_delta_negative_mean": _mean("sum_delta_negative_mean", "valid_delta_negative_mean_count"),
        "valid_positive_sum_count": b["valid_positive_sum_count"],
        "valid_negative_sum_count": b["valid_negative_sum_count"],
        "valid_delta_positive_sum_count": b["valid_delta_positive_sum_count"],
        "valid_delta_negative_sum_count": b["valid_delta_negative_sum_count"],
    }


def _sort_mixed_value(v):
    sv = str(v)
    return (0, int(sv)) if sv.isdigit() else (1, sv)


def _iter_items(fp: Path) -> List[Dict]:
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        return [data]
    return []


def summarize(results_root: Path) -> Dict:
    files = sorted(results_root.glob("PANAS/*/*/*.json"))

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
            panas = item.get("panas", {}) if isinstance(item, dict) else {}
            delta = item.get("delta_from_previous", {}) if isinstance(item, dict) else {}
            if not isinstance(panas, dict):
                continue
            if not isinstance(delta, dict):
                delta = {}

            row = {
                "path": str(fp),
                "style_id": style_id,
                "session_num": session_num,
                "client_id": client_id,
                "positive_sum": _safe_float(panas.get("positive_sum")),
                "negative_sum": _safe_float(panas.get("negative_sum")),
                "positive_mean": _safe_float(panas.get("positive_mean")),
                "negative_mean": _safe_float(panas.get("negative_mean")),
                "delta_positive_sum": _safe_float(delta.get("positive_sum")),
                "delta_negative_sum": _safe_float(delta.get("negative_sum")),
                "delta_positive_mean": _safe_float(delta.get("positive_mean")),
                "delta_negative_mean": _safe_float(delta.get("negative_mean")),
            }
            file_rows.append(row)

            for bucket_map, key in [
                (by_style, style_id),
                (by_session, session_num),
                (by_client, client_id),
            ]:
                b = bucket_map.setdefault(key, _init_bucket())
                _merge(b, panas, delta)

            key_ss = (style_id, session_num)
            b_ss = by_style_session.setdefault(key_ss, _init_bucket())
            _merge(b_ss, panas, delta)

            key_ssc = (style_id, session_num, client_id)
            b_ssc = by_style_session_client.setdefault(key_ssc, _init_bucket())
            _merge(b_ssc, panas, delta)

    overall_bucket = _init_bucket()
    for row in file_rows:
        _merge(
            overall_bucket,
            {
                "positive_sum": row.get("positive_sum"),
                "negative_sum": row.get("negative_sum"),
                "positive_mean": row.get("positive_mean"),
                "negative_mean": row.get("negative_mean"),
            },
            {
                "positive_sum": row.get("delta_positive_sum"),
                "negative_sum": row.get("delta_negative_sum"),
                "positive_mean": row.get("delta_positive_mean"),
                "negative_mean": row.get("delta_negative_mean"),
            },
        )

    payload = {
        "total_files": len(files),
        "total_rows": len(file_rows),
        "overall": _bucket_to_row({"scope": "overall"}, overall_bucket),
        "file_rows": file_rows,
        "by_style": [
            _bucket_to_row({"style_id": s}, b)
            for s, b in sorted(by_style.items(), key=lambda x: _sort_mixed_value(x[0]))
        ],
        "by_session": [
            _bucket_to_row({"session_num": sess}, b)
            for sess, b in sorted(by_session.items(), key=lambda x: _sort_mixed_value(x[0]))
        ],
        "by_client": [
            _bucket_to_row({"client_id": c}, b)
            for c, b in sorted(by_client.items(), key=lambda x: _sort_mixed_value(x[0]))
        ],
        "by_style_session": [
            _bucket_to_row({"style_id": s, "session_num": sess}, b)
            for (s, sess), b in sorted(
                by_style_session.items(),
                key=lambda x: (_sort_mixed_value(x[0][0]), _sort_mixed_value(x[0][1])),
            )
        ],
        "by_style_session_client": [
            _bucket_to_row({"style_id": s, "session_num": sess, "client_id": c}, b)
            for (s, sess, c), b in sorted(
                by_style_session_client.items(),
                key=lambda x: (
                    _sort_mixed_value(x[0][0]),
                    _sort_mixed_value(x[0][1]),
                    _sort_mixed_value(x[0][2]),
                ),
            )
        ],
    }
    return payload


def main():
    cfg = _load_eval_config(DEFAULT_EVAL_CONFIG_PATH)
    default_results_root = str(cfg.get("output_dir", "evaluation/panas/results")).strip()
    if not default_results_root:
        default_results_root = "evaluation/panas/results"
    default_output = str(Path(default_results_root) / "summary_stats.json")

    parser = argparse.ArgumentParser(description="PANAS results 统计")
    parser.add_argument(
        "--results-root",
        type=str,
        default=default_results_root,
        help="评估结果根目录",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=default_output,
        help="汇总输出 JSON 路径",
    )
    args = parser.parse_args()

    root = Path(args.results_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"results_root 不存在: {root}")

    print(f"[统计配置] results_root={root}")
    print(f"[统计配置] output={Path(args.output).resolve()}")

    payload = summarize(root)
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    for name in ["by_style", "by_session", "by_client", "by_style_session", "by_style_session_client"]:
        target = out.with_name(f"summary_{name}.json")
        target.write_text(json.dumps({name: payload.get(name, [])}, ensure_ascii=False, indent=2), encoding="utf-8")

    overall = payload.get("overall", {})
    print(f"[统计完成] files={payload.get('total_files')} rows={payload.get('total_rows')}")
    print(
        "[总体均值] "
        f"positive_sum={overall.get('mean_positive_sum')} | "
        f"negative_sum={overall.get('mean_negative_sum')} | "
        f"positive_mean={overall.get('mean_positive_mean')} | "
        f"negative_mean={overall.get('mean_negative_mean')} | "
        f"delta_positive_sum={overall.get('mean_delta_positive_sum')} | "
        f"delta_negative_sum={overall.get('mean_delta_negative_sum')} | "
        f"delta_positive_mean={overall.get('mean_delta_positive_mean')} | "
        f"delta_negative_mean={overall.get('mean_delta_negative_mean')}"
    )
    print("\n[按session统计]")
    for row in payload.get("by_session", []):
        print(
            f"- session={row.get('session_num')} | count={row.get('count')} | "
            f"positive_mean={row.get('mean_positive_mean')} | "
            f"negative_mean={row.get('mean_negative_mean')} | "
            f"delta_positive_mean={row.get('mean_delta_positive_mean')} | "
            f"delta_negative_mean={row.get('mean_delta_negative_mean')}"
        )
    print(f"[已写入] {out}")


if __name__ == "__main__":
    main()
