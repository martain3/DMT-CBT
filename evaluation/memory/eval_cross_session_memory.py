#!/usr/bin/env python3
"""Cross-session memory effectiveness evaluation.

Lowest-cost setup:
- sample adjacent session pairs according to evaluation/system/eval_spec.yaml
- compare three memory conditions: w/o memory, post-hoc extraction, DMT-CBT memory
- use LLM-as-judge for State Recall, Homework Continuity, and Response Grounding
"""
import argparse
import json
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def normalize_text(x):
    if x is None:
        return ''
    return str(x).replace('\r\n', '\n').strip()


def load_yaml_like_json(path):
    try:
        import yaml
        with open(path, encoding='utf-8') as f:
            return yaml.safe_load(f) or {}
    except Exception:
        # Minimal fallback for this repo's simple YAML files.
        data = {}
        stack = [(0, data)]
        for raw in open(path, encoding='utf-8'):
            if not raw.strip() or raw.lstrip().startswith('#'):
                continue
            indent = len(raw) - len(raw.lstrip(' '))
            line = raw.strip()
            if ':' not in line:
                continue
            key, val = line.split(':', 1)
            key = key.strip()
            val = val.strip()
            while stack and indent < stack[-1][0]:
                stack.pop()
            cur = stack[-1][1]
            if not val:
                obj = {}
                cur[key] = obj
                stack.append((indent + 2, obj))
            else:
                if val.startswith('[') and val.endswith(']'):
                    try:
                        val = json.loads(val.replace("'", '"'))
                    except Exception:
                        val = [v.strip() for v in val[1:-1].split(',') if v.strip()]
                else:
                    val = val.strip('"').strip("'")
                    if str(val).isdigit():
                        val = int(val)
                    elif str(val).lower() in ['true', 'false']:
                        val = str(val).lower() == 'true'
                cur[key] = val
        return data


def load_prompt_config(path):
    cfg = load_yaml_like_json(path) or {}
    llm = cfg.get('llm') or {}
    model = str((llm.get('model') or os.getenv("OPENAI_MODEL", ""))).strip()
    api_key = str((llm.get('api_key') or os.getenv("OPENAI_API_KEY", ""))).strip()
    base_url = str((llm.get('base_url') or os.getenv("OPENAI_BASE_URL", ""))).strip().rstrip('/')
    if not model or not api_key or not base_url:
        raise RuntimeError(f'prompt config llm 配置不完整: {path}')
    return {'model': model, 'api_key': api_key, 'base_url': base_url, 'ssl_verify': True}


def parse_json_object(text):
    if not isinstance(text, str):
        return {}
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}

DEFAULT_SPEC = ROOT / 'evaluation/system/eval_spec.yaml'
DEFAULT_OUT = ROOT / 'runs/memory'

METHODS = {
    'wo_memory': 'w/o memory',
    'posthoc_extraction': 'post-hoc extraction',
    'dmt_memory': 'DMT-CBT memory',
}

SELECT_STAGE_PRIORITY = [
    '家庭作业完成情况',
    '相较于上周的情绪变化',
    '对来访者的情绪变化进行归因',
    '上周发生的消极',
    '上周发生的积极',
    '确认开始讨论的问题',
    '设置初始议程',
    '最近情绪状态',
]


def read_jsonl(path: Path):
    rows = []
    if not path or not path.exists():
        return rows
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_json(path: Path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def resolve_ranges(spec):
    hp = spec.get('hyperparameters', {}) or {}
    styles = hp.get('style', []) or []
    if isinstance(styles, int):
        styles = [styles]
    start_client = int(hp.get('start_client_index', 0))
    end_client = int(hp.get('end_client_index', 0))
    sessions = [int(x) for x in (hp.get('current_session', []) or [])]
    return styles, range(start_client, end_client), sessions


def path_variants(root: Path, style: int, client: int, session: int, suffix: str):
    return [
        root / str(style) / str(client) / f'session{session}.{suffix}',
    ]


def find_path(root: Path, style: int, client: int, session: int, suffix: str):
    for p in path_variants(root, style, client, session, suffix):
        if p.exists():
            return p
    return None


def load_final_state(train_base_root: Path, style: int, client: int, session: int):
    p = find_path(train_base_root, style, client, session, 'jsonl')
    rows = read_jsonl(p) if p else []
    state = (rows[-1].get('state_after') or {}) if rows else {}
    return state, p


def load_dmt_memory(continuity_root: Path, style: int, client: int, session: int):
    p = find_path(continuity_root, style, client, session, 'jsonl')
    rows = read_jsonl(p) if p else []
    state = (rows[-1].get('state') or {}) if rows else {}
    return state, p


def load_posthoc_states(path: Path):
    states = {}
    if not path.exists():
        return states
    for row in read_jsonl(path):
        key = (int(row['style']), int(row['client']), int(row['session_num']))
        states[key] = row.get('api_state') or {}
    return states


def render_state(state, max_chars=1800):
    if not state:
        return '{}'
    text = json.dumps(state, ensure_ascii=False, indent=2)
    return text[:max_chars] + ('\n...(truncated)' if len(text) > max_chars else '')


def render_dialogue_context(items, max_chars=1600):
    lines = []
    for item in items:
        role = item.get('role')
        content = normalize_text(item.get('content', ''))
        if not content:
            continue
        if role == 'assistant':
            lines.append(f'Therapist: {content}')
        elif role == 'user':
            lines.append(f'Client: {content}')
    text = '\n'.join(lines)
    return text[-max_chars:] if len(text) > max_chars else text


def actual_stage_name(row):
    return row.get('advanced_from_stage_name') or row.get('stage_name') or ''


def select_memory_sensitive_row(rows):
    for pat in SELECT_STAGE_PRIORITY:
        for r in rows:
            if pat in str(actual_stage_name(r)):
                return r, pat
    return (rows[0], 'fallback_first_turn') if rows else ({}, 'missing')


def get_response_context(datasets_compair_root, style, client, session, turn_num):
    p = find_path(datasets_compair_root, style, client, session, 'json')
    if not p:
        return '', '', p
    data = read_json(p)
    idx = max(0, (int(turn_num) - 1) * 2)
    current_response = ''
    if idx < len(data) and data[idx].get('role') == 'assistant':
        current_response = normalize_text(data[idx].get('content', ''))
    context = render_dialogue_context(data[max(0, idx - 8):idx])
    return context, current_response, p


def build_samples(spec_path=DEFAULT_SPEC, out_dir=DEFAULT_OUT):
    spec = load_yaml_like_json(spec_path)
    styles, clients, sessions = resolve_ranges(spec)
    hp = spec.get('hyperparameters', {}) or {}
    train_base_root = Path(hp.get('source_root', ROOT / 'data/DMTCorpus/eval/trajectories'))
    mem_cfg = spec.get('api_memory_eval', {}) or {}
    datasets_compair_root = Path(mem_cfg.get('datasets_compair_root', ROOT / 'data/DMTCorpus/eval/dialogues'))
    continuity_root = ROOT / 'data/DMTCorpus/eval/continuity'
    posthoc_path = ROOT / 'runs/system/api_memory_eval_generations.jsonl'
    posthoc_states = load_posthoc_states(posthoc_path)

    excluded = set()
    if train_base_root.resolve() == ROOT / 'data/DMTCorpus/eval/trajectories':
        entries = read_json(ROOT / 'data/DMTCorpus/manifest.json')['splits']['eval']['sessions']
        excluded = {(x['style_id'], x['case_id'], x['session']) for x in entries
                    if x['trajectory_status'] != 'complete'}
    samples = []
    for style in styles:
        for client in clients:
            for session in sessions:
                if session <= min(sessions):
                    continue
                prev_session = session - 1
                if any((style, client, n) in excluded for n in (prev_session, session)):
                    continue
                prev_gold, prev_gold_path = load_final_state(train_base_root, style, client, prev_session)
                dmt_state, dmt_path = load_dmt_memory(continuity_root, style, client, prev_session)
                posthoc_state = posthoc_states.get((style, client, prev_session), {})
                current_path = find_path(train_base_root, style, client, session, 'jsonl')
                rows = read_jsonl(current_path) if current_path else []
                if not prev_gold_path or not rows or not dmt_path:
                    continue
                selected, reason = select_memory_sensitive_row(rows)
                turn_num = int(selected.get('turn_num', 1) or 1)
                context, response, dialogue_path = get_response_context(
                    datasets_compair_root, style, client, session, turn_num
                )
                if not response:
                    response = normalize_text(((selected.get('therapist') or {}).get('text')) or '')
                sample = {
                    'sample_id': f'style{style}_client{client}_s{prev_session}_to_s{session}_turn{turn_num}',
                    'style': style,
                    'client': client,
                    'previous_session': prev_session,
                    'current_session': session,
                    'selected_turn_num': turn_num,
                    'selected_stage_name': actual_stage_name(selected),
                    'raw_stage_name': selected.get('stage_name', ''),
                    'selection_reason': reason,
                    'reference_prior_state': prev_gold,
                    'reference_prior_state_path': str(prev_gold_path) if prev_gold_path else None,
                    'method_memories': {
                        'wo_memory': {},
                        'posthoc_extraction': posthoc_state,
                        'dmt_memory': dmt_state,
                    },
                    'memory_paths': {
                        'posthoc_extraction': str(posthoc_path),
                        'dmt_memory': str(dmt_path) if dmt_path else None,
                    },
                    'current_context': context,
                    'therapist_response': response,
                    'current_dialogue_path': str(dialogue_path) if dialogue_path else None,
                }
                samples.append(sample)
    out_path = Path(out_dir) / 'cross_session_memory_samples.json'
    write_json(out_path, samples)
    return out_path, samples


def build_judge_prompt(sample, method_key):
    method_name = METHODS[method_key]
    candidate_memory = sample['method_memories'].get(method_key) or {}
    ref_homework = ''
    ref = sample.get('reference_prior_state') or {}
    for key in ['家庭作业', '家庭作业反馈', '行为计划', '自我治疗计划']:
        if key in ref and ref[key]:
            ref_homework += f'{key}: {ref[key]}\n'
    if not ref_homework:
        ref_homework = 'No explicit homework-related field in the reference prior state.'
    return f"""You are evaluating cross-session memory effectiveness in CBT dialogue generation.

Evaluate the METHOD using the provided candidate prior-session memory and the therapist response in the next session.

METHOD: {method_name}

REFERENCE PRIOR-SESSION CBT STATE:
{render_state(sample['reference_prior_state'])}

CANDIDATE PRIOR-SESSION MEMORY USED BY METHOD:
{render_state(candidate_memory)}

HOMEWORK-RELATED REFERENCE:
{ref_homework.strip()}

CURRENT SESSION CONTEXT BEFORE THE THERAPIST RESPONSE:
{sample['current_context'] or '(empty)'}

THERAPIST RESPONSE TO EVALUATE:
{sample['therapist_response']}

Scoring criteria, all scores are integers from 1 to 5:

1) state_recall:
1 = candidate memory does not recall prior CBT state;
3 = recalls some general prior state but misses important CBT details;
5 = accurately preserves clinically important prior CBT state.

2) homework_continuity:
1 = no recall/review/adaptation of prior homework or action plan;
3 = generic homework reference or partial recall;
5 = accurately recalls prior homework/action plan and supports review or adaptation in the next session.
If the reference prior state has no homework/action-plan information, score based on whether the method appropriately avoids hallucinating homework.

3) response_grounding:
1 = therapist response does not use prior-session information;
3 = generic reference to prior sessions or weak grounding;
5 = accurately uses prior-session information and integrates it into the current CBT intervention.
Only credit prior-session information that is supported by the candidate memory, not information merely visible in the current context.

Also detect memory errors:
- contradiction: response or candidate memory conflicts with reference prior state.
- hallucination: response or candidate memory invents prior-session information not supported by reference/current context.
- omission: important prior-session information should be used here but is absent.

Return ONLY a JSON object:
{{
  "state_recall": 1,
  "homework_continuity": 1,
  "response_grounding": 1,
  "contradiction": false,
  "hallucination": false,
  "omission": false,
  "rationale": "brief reason in Chinese or English"
}}
"""


_OPENAI_CLIENT_CACHE = {}


def call_llm(llm_cfg, prompt, timeout_sec=60, max_retries=2):
    """Call an OpenAI-compatible chat completion API.

    Prefer the OpenAI SDK because it provides clearer errors, request timeouts,
    and retry behavior. A urllib fallback is kept for minimal environments.
    """
    model = llm_cfg['model']
    api_key = llm_cfg['api_key']
    base_url = llm_cfg['base_url'].rstrip('/')
    try:
        from openai import OpenAI
        cache_key = (api_key, base_url, int(timeout_sec), int(max_retries))
        client = _OPENAI_CLIENT_CACHE.get(cache_key)
        if client is None:
            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=float(timeout_sec),
                max_retries=int(max_retries),
            )
            _OPENAI_CLIENT_CACHE[cache_key] = client
        resp = client.chat.completions.create(
            model=model,
            messages=[{'role': 'user', 'content': prompt}],
            temperature=0.0,
            max_tokens=512,
        )
        text = (resp.choices[0].message.content or '').strip()
        if text:
            return text, 1
        raise RuntimeError('empty response from OpenAI-compatible API')
    except ImportError:
        pass

    url = f"{base_url}/chat/completions"
    headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {api_key}'}
    payload = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0.0,
        'max_tokens': 512,
    }
    verify_ssl = bool(llm_cfg.get('ssl_verify', True))
    ssl_context = ssl.create_default_context() if verify_ssl else ssl._create_unverified_context()
    last = ''
    for attempt in range(1, int(max_retries) + 1):
        req = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'), headers=headers, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=int(timeout_sec), context=ssl_context) as resp:
                body = resp.read().decode('utf-8')
            data = json.loads(body)
            text = ((((data.get('choices') or [{}])[0].get('message') or {}).get('content')) or '').strip()
            if text:
                return text, attempt
            last = 'empty response'
        except urllib.error.HTTPError as exc:
            last = exc.read().decode('utf-8', errors='ignore') or str(exc)
        except Exception as exc:
            last = str(exc)
        if attempt < int(max_retries):
            time.sleep(min(2 * attempt, 6))
    raise RuntimeError(f'LLM judge failed: {last}')


def clamp_score(x):
    try:
        v = int(x)
    except Exception:
        return None
    return max(1, min(5, v))


def normalize_judge(obj):
    out = {
        'state_recall': clamp_score(obj.get('state_recall')),
        'homework_continuity': clamp_score(obj.get('homework_continuity')),
        'response_grounding': clamp_score(obj.get('response_grounding')),
        'contradiction': bool(obj.get('contradiction', False)),
        'hallucination': bool(obj.get('hallucination', False)),
        'omission': bool(obj.get('omission', False)),
        'rationale': str(obj.get('rationale', '')).strip(),
    }
    return out


def run_judge(args):
    samples_path = Path(args.samples)
    if not samples_path.exists():
        _, samples = build_samples(args.spec, args.out_dir)
    else:
        samples = read_json(samples_path)

    if args.limit:
        samples = samples[: int(args.limit)]

    llm_cfg = load_prompt_config(Path(args.prompt_config))
    llm_cfg['ssl_verify'] = not args.no_ssl_verify
    out_dir = Path(args.out_dir)
    gen_path = out_dir / 'cross_session_memory_judgments.jsonl'

    done = set()
    if gen_path.exists() and not args.overwrite:
        for row in read_jsonl(gen_path):
            done.add((row.get('sample_id'), row.get('method')))

    for sample in samples:
        for method_key in METHODS:
            if (sample['sample_id'], method_key) in done:
                continue
            prompt = build_judge_prompt(sample, method_key)
            if args.dry_run:
                raw = '{"state_recall": 1, "homework_continuity": 1, "response_grounding": 1, "contradiction": false, "hallucination": false, "omission": false, "rationale": "dry run"}'
                attempts = 0
            else:
                raw, attempts = call_llm(llm_cfg, prompt, args.timeout_sec, args.max_retries)
            parsed = normalize_judge(parse_json_object(raw))
            row = {
                'sample_id': sample['sample_id'],
                'style': sample['style'],
                'client': sample['client'],
                'previous_session': sample['previous_session'],
                'current_session': sample['current_session'],
                'selected_turn_num': sample['selected_turn_num'],
                'selected_stage_name': sample['selected_stage_name'],
                'method': method_key,
                'method_name': METHODS[method_key],
                'judge_model': llm_cfg['model'],
                'attempts': attempts,
                'raw_output': raw,
                'scores': parsed,
            }
            append_jsonl(gen_path, row)
            print(f"wrote {sample['sample_id']} {method_key}: {parsed}")
    return gen_path


def summarize(judgment_path: Path, out_dir: Path):
    rows = read_jsonl(judgment_path)
    by_method = {}
    for r in rows:
        m = r['method']
        by_method.setdefault(m, []).append(r)
    summary = {}
    for m, rs in by_method.items():
        def mean_metric(k):
            vals = [x['scores'].get(k) for x in rs if x.get('scores', {}).get(k) is not None]
            return sum(vals) / len(vals) if vals else None
        summary[m] = {
            'method_name': METHODS.get(m, m),
            'n': len(rs),
            'state_recall': mean_metric('state_recall'),
            'homework_continuity': mean_metric('homework_continuity'),
            'response_grounding': mean_metric('response_grounding'),
            'memory_error_rate': sum(1 for x in rs if x['scores'].get('contradiction') or x['scores'].get('hallucination') or x['scores'].get('omission')) / len(rs) if rs else None,
            'contradiction_rate': sum(1 for x in rs if x['scores'].get('contradiction')) / len(rs) if rs else None,
            'hallucination_rate': sum(1 for x in rs if x['scores'].get('hallucination')) / len(rs) if rs else None,
            'omission_rate': sum(1 for x in rs if x['scores'].get('omission')) / len(rs) if rs else None,
        }
    payload = {'judgment_path': str(judgment_path), 'summary': summary, 'total_judgments': len(rows)}
    out_path = out_dir / 'cross_session_memory_summary.json'
    write_json(out_path, payload)
    return out_path, payload


def write_latex(summary_path: Path, out_dir: Path):
    payload = read_json(summary_path)
    order = ['wo_memory', 'posthoc_extraction', 'dmt_memory']
    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\small',
        r'\setlength{\tabcolsep}{5pt}',
        r'\renewcommand{\arraystretch}{1.15}',
        r'\begin{tabular}{lcccc}',
        r'\toprule',
        r'\textbf{Method} & \textbf{State Recall} & \textbf{Homework} & \textbf{Grounding} & \textbf{Error Rate} \\',
        r'\midrule',
    ]
    for m in order:
        s = payload['summary'].get(m)
        if not s:
            continue
        name = s['method_name']
        if m == 'dmt_memory':
            name = r'\textbf{DMT-CBT memory}'
        def fmt(x): return '--' if x is None else f'{x:.3f}'
        lines.append(f"{name} & {fmt(s['state_recall'])} & {fmt(s['homework_continuity'])} & {fmt(s['response_grounding'])} & {fmt(s['memory_error_rate'])} \\")
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\caption{Cross-session memory effectiveness analysis. Scores are rated by an LLM judge on a 1--5 scale; lower error rate is better.}',
        r'\label{tab:cross_session_memory}',
        r'\end{table}',
        '',
    ]
    out_path = out_dir / 'cross_session_memory_table.tex'
    out_path.write_text('\n'.join(lines), encoding='utf-8')
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', default=str(DEFAULT_SPEC))
    ap.add_argument('--out-dir', default=str(DEFAULT_OUT))
    ap.add_argument('--prompt-config', default=str(ROOT / 'evaluation/judge.example.yaml'))
    ap.add_argument('--samples', default=str(ROOT / 'runs/memory/cross_session_memory_samples.json'))
    ap.add_argument('--build-only', action='store_true')
    ap.add_argument('--summarize-only', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--limit', type=int, default=0, help='Limit number of samples before multiplying by methods.')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--timeout-sec', type=int, default=180)
    ap.add_argument('--max-retries', type=int, default=3)
    ap.add_argument('--no-ssl-verify', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples_path, samples = build_samples(Path(args.spec), out_dir)
    print(f'built samples: {samples_path} n={len(samples)}')
    if args.build_only:
        return

    judgment_path = out_dir / 'cross_session_memory_judgments.jsonl'
    if not args.summarize_only:
        judgment_path = run_judge(args)
    summary_path, payload = summarize(judgment_path, out_dir)
    tex_path = write_latex(summary_path, out_dir)
    print(f'summary: {summary_path}')
    print(json.dumps(payload['summary'], ensure_ascii=False, indent=2))
    print(f'latex: {tex_path}')


if __name__ == '__main__':
    main()
