import json
import math
from collections import defaultdict
from pathlib import Path

RESULTS_ROOT = Path('runs/ctrs')
DROPPED_PATH = Path('runs/quality_control/dropped_sessions_case_study.json')
OUT_JSON = Path('runs/ctrs/filter_effect_summary.json')
OUT_TEX = Path('runs/ctrs/filter_effect_table.tex')


def parse_score(value):
    try:
        v = int(str(value).strip())
    except Exception:
        return None
    return v if 0 <= v <= 6 else None


def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def sd(xs):
    if len(xs) <= 1:
        return float('nan')
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def welch_t(a, b):
    ma, mb = mean(a), mean(b)
    va, vb = sd(a) ** 2, sd(b) ** 2
    na, nb = len(a), len(b)
    t = (ma - mb) / math.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb) ** 2 / (((va / na) ** 2) / (na - 1) + ((vb / nb) ** 2) / (nb - 1))
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(t), df))
    except Exception:
        p = None
    return t, df, p


def collect_scores():
    rows = []
    for fp in sorted(RESULTS_ROOT.glob('*/*/*/*.json')):
        metric, style, session, client_file = fp.relative_to(RESULTS_ROOT).parts[:4]
        client = client_file[:-5]
        data = json.loads(fp.read_text(encoding='utf-8'))
        scores = []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                continue
            value = item.get(metric, item.get('score', item.get('Score', item.get('ctrs_score'))))
            score = parse_score(value)
            if score is not None:
                scores.append(score)
        if scores:
            rows.append({
                'metric': metric,
                'style': style,
                'session': int(session),
                'client': client,
                'key': (style, client, int(session)),
                'score': mean(scores),
            })
    return rows


def collect_drop_keys():
    dropped = json.loads(DROPPED_PATH.read_text(encoding='utf-8'))
    all_keys = set()
    low_ctrs_keys = set()
    reason_counts = defaultdict(int)
    for item in dropped:
        key = (str(item.get('style_id')), str(item.get('client_id')), int(item.get('session_num')))
        reason = item.get('reason', 'unknown')
        all_keys.add(key)
        reason_counts[reason] += 1
        if reason == 'low_ctrs':
            low_ctrs_keys.add(key)
    return all_keys, low_ctrs_keys, dict(reason_counts)


def summarize(rows, drop_keys):
    by_session = defaultdict(list)
    by_metric = defaultdict(lambda: {'before': [], 'kept': [], 'removed': []})
    for row in rows:
        by_session[row['key']].append(row['score'])
        bucket = 'removed' if row['key'] in drop_keys else 'kept'
        by_metric[row['metric']]['before'].append(row['score'])
        by_metric[row['metric']][bucket].append(row['score'])

    session_rows = []
    for key, vals in by_session.items():
        if len(vals) == 6:
            session_rows.append({'key': key, 'overall': mean(vals)})

    before = [x['overall'] for x in session_rows]
    kept = [x['overall'] for x in session_rows if x['key'] not in drop_keys]
    removed = [x['overall'] for x in session_rows if x['key'] in drop_keys]
    t, df, p = welch_t(before, kept)

    dim_rows = []
    for metric in sorted(by_metric):
        before_m = by_metric[metric]['before']
        kept_m = by_metric[metric]['kept']
        removed_m = by_metric[metric]['removed']
        t_m, df_m, p_m = welch_t(before_m, kept_m)
        dim_rows.append({
            'metric': metric,
            'before': mean(before_m),
            'kept': mean(kept_m),
            'removed': mean(removed_m),
            'delta': mean(kept_m) - mean(before_m),
            'p': p_m,
        })

    return {
        'n_before': len(before),
        'n_kept': len(kept),
        'n_removed': len(removed),
        'drop_rate': len(removed) / len(before),
        'before_mean': mean(before),
        'before_sd': sd(before),
        'kept_mean': mean(kept),
        'kept_sd': sd(kept),
        'removed_mean': mean(removed),
        'removed_sd': sd(removed),
        'delta': mean(kept) - mean(before),
        'relative_delta_pct': (mean(kept) - mean(before)) / mean(before) * 100,
        'welch_t': t,
        'welch_df': df,
        'welch_p': p,
        'by_metric': dim_rows,
    }


def fmt(x, n=3):
    return f'{x:.{n}f}' if x is not None and not math.isnan(x) else '--'


def main():
    if not DROPPED_PATH.is_file():
        raise SystemExit(f"Provide your own filter log at {DROPPED_PATH}")
    rows = collect_scores()
    all_keys, low_keys, reason_counts = collect_drop_keys()
    all_summary = summarize(rows, all_keys)
    low_summary = summarize(rows, low_keys)

    payload = {
        'note': 'Before/after comparison reuses the same CTRS judgments and removes dropped sessions by key; Welch t-test compares before vs kept session-level overall CTRS.',
        'results_root': str(RESULTS_ROOT),
        'dropped_path': str(DROPPED_PATH),
        'reason_counts_in_drop_file': reason_counts,
        'all_filters': all_summary,
        'low_ctrs_only': low_summary,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    tex = rf'''
\begin{{table}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{5pt}}
\renewcommand{{\arraystretch}}{{1.12}}
\begin{{tabular}}{{lccccc}}
\toprule
\textbf{{Filtering rule}} & \textbf{{Before}} & \textbf{{After}} & \textbf{{$\Delta$}} & \textbf{{Removed}} & \textbf{{$p$}} \\
\midrule
Low-CTRS only & {fmt(low_summary['before_mean'])} & {fmt(low_summary['kept_mean'])} & +{fmt(low_summary['delta'])} & {fmt(low_summary['removed_mean'])} & {fmt(low_summary['welch_p'])} \\
All QC filters & {fmt(all_summary['before_mean'])} & {fmt(all_summary['kept_mean'])} & +{fmt(all_summary['delta'])} & {fmt(all_summary['removed_mean'])} & {fmt(all_summary['welch_p'])} \\
\bottomrule
\end{{tabular}}
\caption{{Effect of quality-control filtering on CTRS scores. Before/after scores are computed from the same CTRS judgments; $p$ is from a Welch t-test comparing all pre-filter sessions with retained sessions.}}
\label{{tab:ctrs_filter_effect}}
\end{{table}}
'''.strip()
    OUT_TEX.write_text(tex + '\n', encoding='utf-8')

    print(json.dumps({
        'all_filters': {k: all_summary[k] for k in ['n_before','n_kept','n_removed','drop_rate','before_mean','kept_mean','delta','welch_p']},
        'low_ctrs_only': {k: low_summary[k] for k in ['n_before','n_kept','n_removed','drop_rate','before_mean','kept_mean','delta','welch_p']},
        'output_json': str(OUT_JSON),
        'output_tex': str(OUT_TEX),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
