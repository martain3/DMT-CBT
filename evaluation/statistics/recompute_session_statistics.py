"""Compare two sets of session ratings on matched source cases."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


CTRS = ("Understanding", "Interpersonal", "Collaboration", "Guided Discovery", "Focus", "Strategy")
CTRS_FIELDS = dict(zip(CTRS, ("Understanding", "INTERPERSONAL", "COLLABORATION", "Discovery", "FOCUS", "Strategy")))
WAI = ("Task", "Goal", "Bond")


def load_scores(root, metrics, *, allow_partial=False):
    scores = {}
    invalid = Counter()
    archive_formats = CTRS_FIELDS if metrics[0] == CTRS[0] else {metric: "WAI" for metric in WAI}
    for metric, field in archive_formats.items():
        values = {}
        for path in sorted((root / field).glob("*/*/*.json")):
            style, session = map(int, path.relative_to(root / field).parts[:2])
            case = int(path.stem)
            records = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(records, dict) and allow_partial:
                records = [records]
            if not isinstance(records, list) or len(records) != 1:
                if allow_partial:
                    invalid[metric] += 1
                    continue
                raise ValueError(f"Expected a single rating: {path}")
            row = records[0]
            if tuple(int(row[k]) for k in ("client_id", "style_id", "session_num")) != (case, style, session):
                raise ValueError(f"Rating identity differs from its path: {path}")
            if field == "WAI":
                wai = row.get("wai") or {}
                score = wai.get(metric.lower() + "_sum")
                valid = wai.get("answered_count") == 12 and isinstance(score, (int, float)) and 4 <= score <= 20
                value = score / 4 if valid else None
            else:
                try:
                    score = int(str(row.get(field)).strip())
                    value = score if 0 <= score <= 6 else None
                except (TypeError, ValueError):
                    value = None
            if value is None:
                invalid[metric] += 1
            else:
                values[(case, style, session)] = value
        if not values and not allow_partial:
            raise ValueError(f"No valid {metric} ratings in {root}")
        scores[metric] = values
    if "Overall" in metrics:
        keys = set.intersection(*(set(scores[m]) for m in CTRS))
        scores["Overall"] = {key: sum(scores[m][key] for m in CTRS) for key in keys}
        invalid["Overall"] = len(set.union(*(set(scores[m]) for m in CTRS)) - keys)
    return scores, invalid


def paired(full, control, rng):
    by_case = defaultdict(list)
    keys = sorted(full.keys() & control.keys())
    for key in keys:
        by_case[key[0]].append((full[key], control[key]))
    case_means = np.array([np.mean(rows, axis=0) for rows in by_case.values()])
    n = len(case_means)
    if n < 2:
        raise ValueError("At least two matched source cases are required")
    diff = case_means[:, 0] - case_means[:, 1]
    boot = diff[rng.integers(n, size=(50_000, n))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    p_value = stats.ttest_1samp(diff, popmean=0).pvalue
    if np.ptp(diff) == 0:
        p_value = 1.0 if diff[0] == 0 else float("nan")
    return dict(
        n_cases=n, n_pairs=len(keys), n_trajectories=len({k[:2] for k in keys}),
        full_paired_mean=case_means[:, 0].mean(), control_paired_mean=case_means[:, 1].mean(),
        delta=diff.mean(), case_delta_sd=diff.std(ddof=1), ci_lower=lo, ci_upper=hi,
        p_raw=p_value, min_pairs_per_case=min(map(len, by_case.values())),
        max_pairs_per_case=max(map(len, by_case.values())),
        case_ids=",".join(map(str, by_case)),
    )


def adjust_holm(rows):
    valid = sorted((row for row in rows if np.isfinite(row["p_raw"])), key=lambda row: row["p_raw"])
    adjusted = 0.0
    for i, row in enumerate(valid):
        adjusted = min(1.0, max(adjusted, (len(rows) - i) * row["p_raw"]))
        row["p_holm"] = adjusted


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--metric", choices=("ctrs", "wai", "ablation"), required=True)
    parser.add_argument("--full", type=Path, required=True, help="Rating directory for DMT-CBT")
    parser.add_argument("--control", type=Path, nargs="+", required=True, help="Control rating directories")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    metrics = {"ctrs": CTRS, "wai": WAI, "ablation": CTRS + ("Overall",)}[args.metric]
    full_scores, _ = load_scores(args.full, metrics)
    audit, comparisons = [], []
    for source in [args.full, *args.control]:
        scores, invalid = load_scores(source, metrics)
        for metric in metrics:
            values = scores[metric]
            by_case = defaultdict(list)
            for (case, style, session), score in values.items():
                by_case[case].append(score)
            means = [np.mean(x) for x in by_case.values()]
            audit.append(dict(
                metric=metric, source=str(source), n_sessions=len(values), n_cases=len(means),
                invalid_or_incomplete=invalid[metric], session_mean=np.mean(list(values.values())),
                case_mean=np.mean(means), case_sd=np.std(means, ddof=1) if len(means) > 1 else None,
            ))
            if source != args.full:
                row = dict(control=str(source), metric=metric)
                row.update(paired(full_scores[metric], values, rng))
                row["p_holm"] = ""
                comparisons.append(row)
    if not comparisons:
        parser.error("Choose a control directory different from --full")
    adjust_holm(comparisons)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "session_score_source_audit.csv", audit)
    write_csv(args.out_dir / "case_paired_statistics.csv", comparisons)
    print(f"Wrote {len(comparisons)} case-paired comparisons and {len(audit)} source checks.")


if __name__ == "__main__":
    main()
