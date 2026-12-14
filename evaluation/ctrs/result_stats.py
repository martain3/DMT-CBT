import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_RESULTS_ROOT = Path("runs/ctrs")
DEFAULT_OUTPUT_PATH = Path("runs/ctrs/summary_stats.json")


def parse_score(value) -> Optional[int]:
    try:
        v = int(str(value).strip())
    except Exception:
        return None
    if 0 <= v <= 6:
        return v
    return None


def extract_score(item: Dict, metric_name: str) -> Optional[int]:
    if not isinstance(item, dict):
        return None
    # 优先读指标同名字段，例如 Strategy / FOCUS / INTERPERSONAL ...
    if metric_name in item:
        return parse_score(item.get(metric_name))
    # 兼容通用字段
    for k in ("score", "Score", "ctrs_score"):
        if k in item:
            return parse_score(item.get(k))
    return None


def analyze_file(path: Path, results_root: Path) -> Optional[Dict]:
    # 预期结构: results/{metric}/{style}/{session}/{client}.json
    rel = path.relative_to(results_root)
    parts = rel.parts
    if len(parts) < 4:
        return None
    metric, style_id, session_num = parts[0], parts[1], parts[2]
    client_file = parts[3]
    clients_id = client_file.rsplit(".", 1)[0]

    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else []
    scores = []
    for row in rows:
        s = extract_score(row, metric)
        if s is not None:
            scores.append(s)

    distribution = {str(i): 0 for i in range(0, 7)}
    for s in scores:
        distribution[str(s)] += 1

    return {
        "path": str(path),
        "metric": metric,
        "style_id": style_id,
        "session_num": session_num,
        "clients_id": clients_id,
        "count": len(rows),
        "valid_score_count": len(scores),
        "mean_score": (sum(scores) / len(scores)) if scores else None,
        "score_distribution": distribution,
    }


def _init_bucket():
    return {"count": 0, "valid_score_count": 0, "sum_score": 0.0, "score_distribution": {str(i): 0 for i in range(0, 7)}}


def _merge_bucket(bucket: Dict, fs: Dict):
    bucket["count"] += fs.get("count", 0)
    valid_cnt = fs.get("valid_score_count", 0)
    bucket["valid_score_count"] += valid_cnt
    mean = fs.get("mean_score")
    if mean is not None and valid_cnt > 0:
        bucket["sum_score"] += float(mean) * valid_cnt
    dist = fs.get("score_distribution", {}) or {}
    for i in range(0, 7):
        k = str(i)
        bucket["score_distribution"][k] += int(dist.get(k, 0))


def _bucket_to_row(base: Dict, bucket: Dict) -> Dict:
    valid = bucket["valid_score_count"]
    mean_score = (bucket["sum_score"] / valid) if valid > 0 else None
    row = dict(base)
    row.update(
        {
            "count": bucket["count"],
            "valid_score_count": valid,
            "mean_score": mean_score,
            "score_distribution": dict(bucket["score_distribution"]),
        }
    )
    return row


def aggregate(file_stats: List[Dict]) -> Dict:
    # 聚合维度:
    # 1) metric
    # 2) metric/style
    # 3) metric/style/session
    by_metric: Dict[str, Dict] = {}
    by_metric_style: Dict[Tuple[str, str], Dict] = {}
    by_triplet: Dict[Tuple[str, str, str], Dict] = {}
    by_session: Dict[str, Dict] = {}

    for fs in file_stats:
        metric = fs["metric"]
        style_id = fs["style_id"]
        session_num = fs["session_num"]
        m = by_metric.setdefault(metric, _init_bucket())
        _merge_bucket(m, fs)

        ms_key = (metric, style_id)
        ms = by_metric_style.setdefault(ms_key, _init_bucket())
        _merge_bucket(ms, fs)

        k = (metric, style_id, session_num)
        t = by_triplet.setdefault(k, _init_bucket())
        _merge_bucket(t, fs)

        s_key = str(session_num)
        s_obj = by_session.setdefault(s_key, _init_bucket())
        _merge_bucket(s_obj, fs)

    metric_stats = []
    for metric, obj in sorted(by_metric.items(), key=lambda x: x[0]):
        metric_stats.append(_bucket_to_row({"metric": metric}, obj))

    metric_style_stats = []
    for (metric, style_id), obj in sorted(by_metric_style.items(), key=lambda x: (x[0][0], x[0][1])):
        metric_style_stats.append(_bucket_to_row({"metric": metric, "style_id": style_id}, obj))

    triplet_stats = []
    for (metric, style_id, session_num), obj in sorted(by_triplet.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        triplet_stats.append(_bucket_to_row({"metric": metric, "style_id": style_id, "session_num": session_num}, obj))

    session_stats = []
    for session_num, obj in sorted(by_session.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else str(x[0])):
        session_stats.append(_bucket_to_row({"session_num": session_num}, obj))

    # nested tree: metric -> style -> session
    nested: Dict[str, Dict] = {}
    for row in triplet_stats:
        metric = str(row["metric"])
        style = str(row["style_id"])
        session = str(row["session_num"])
        nested.setdefault(metric, {}).setdefault(style, {})[session] = {
            "count": row["count"],
            "valid_score_count": row["valid_score_count"],
            "mean_score": row["mean_score"],
            "score_distribution": row["score_distribution"],
        }

    return {
        "by_metric": metric_stats,
        "by_metric_style": metric_style_stats,
        "by_metric_style_session": triplet_stats,
        "by_session": session_stats,
        "by_metric_style_session_nested": nested,
    }


def main():
    parser = argparse.ArgumentParser(description="CTRS results 统计（数量 + 均值）")
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT), help="评估结果根目录")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="汇总输出 JSON 文件")
    args = parser.parse_args()

    results_root = Path(args.results_root).resolve()
    output_path = Path(args.output).resolve()
    if not results_root.exists():
        raise FileNotFoundError(f"results root 不存在: {results_root}")

    files = sorted(results_root.rglob("*.json"))
    file_stats = []
    for fp in files:
        try:
            fs = analyze_file(fp, results_root)
            if fs:
                file_stats.append(fs)
        except Exception:
            continue

    summary = aggregate(file_stats)
    payload = {
        "results_root": str(results_root),
        "total_files": len(file_stats),
        "file_stats": file_stats,
        "summary": summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    by_session_path = output_path.with_name("summary_by_session.json")
    by_session_path.write_text(
        json.dumps({"by_session": summary.get("by_session", [])}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    nested_path = output_path.with_name("summary_by_metric_style_session.json")
    nested_path.write_text(
        json.dumps(
            {"by_metric_style_session_nested": summary.get("by_metric_style_session_nested", {})},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[统计完成] 文件数: {len(file_stats)}")
    for row in summary["by_metric"]:
        print(
            f"- {row['metric']}: count={row['count']}, "
            f"valid={row['valid_score_count']}, mean={row['mean_score']}"
        )
    print(f"[已写入] {output_path}")
    print(f"[已写入] {by_session_path}")
    print(f"[已写入] {nested_path}")
    print("\n[终端展示] summary_by_metric_style_session")
    nested = summary.get("by_metric_style_session_nested", {})
    for metric in sorted(nested.keys()):
        print(f"- metric: {metric}")
        styles = nested.get(metric, {})
        for style_id in sorted(styles.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            print(f"  - style: {style_id}")
            sessions = styles.get(style_id, {})
            for session_num in sorted(sessions.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
                row = sessions[session_num]
                print(
                    f"    - session: {session_num} | "
                    f"count={row.get('count')} | "
                    f"valid={row.get('valid_score_count')} | "
                    f"mean={row.get('mean_score')}"
                )


if __name__ == "__main__":
    main()
