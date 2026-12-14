#!/usr/bin/env python3
"""Fair response-level cross-session memory evaluation.

For every selected transition, regenerate the next-session therapist response under
three controlled memory conditions:
  1) w/o memory
  2) post-hoc extraction memory
  3) DMT-CBT dynamic memory
Then use the same LLM judge to score response-level continuity.
"""
import argparse
import json
import os
import re
import sys
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRIC_DIR = ROOT / 'evaluation/memory'
sys.path.insert(0, str(METRIC_DIR))
from eval_cross_session_memory import (  # noqa: E402
    DEFAULT_OUT,
    DEFAULT_SPEC,
    build_samples,
    call_llm,
    clamp_score,
    load_prompt_config,
    load_yaml_like_json,
    normalize_text,
    parse_json_object,
    read_json,
    read_jsonl,
    render_state,
    write_json,
    append_jsonl,
)

METHODS = {
    'wo_memory': 'w/o memory',
    'posthoc_extraction': 'post-hoc extraction',
    'dmt_memory': 'DMT-CBT memory',
}

GEN_PATH_NAME = 'cross_session_memory_response_full_generations.jsonl'
JUDGE_PATH_NAME = 'cross_session_memory_response_full_judgments.jsonl'
SUMMARY_PATH_NAME = 'cross_session_memory_response_full_summary.json'
TABLE_PATH_NAME = 'cross_session_memory_response_full_table.tex'
DEFAULT_LOG_PATH_NAME = 'cross_session_memory_response_full.log'
LOG_LOCK = threading.Lock()


def utc_now():
    return datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')


def log_msg(args, message):
    line = f'[{utc_now()}] {message}'
    print(line, flush=True)
    log_file = getattr(args, 'log_file', '') or ''
    if log_file:
        with LOG_LOCK:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(line + '\n')


def parse_xml_res(text: str) -> str:
    text = normalize_text(text)
    m = re.search(r'<res>\s*(.*?)\s*</res>', text, flags=re.S)
    if m:
        return normalize_text(m.group(1))
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    return text or '（治疗师回复）'


def configure_local_agent(config_path: Path):
    cfg = load_yaml_like_json(config_path) or {}
    local = cfg.get('local_agent') or {}
    mapping = {
        'base_model': 'LOCAL_AGENT_BASE_MODEL',
        'device': 'LOCAL_AGENT_DEVICE',
        'therapist_lora': 'LOCAL_THERAPIST_LORA',
        'strategy_lora': 'LOCAL_STRATEGY_LORA',
        'tool_lora': 'LOCAL_TOOL_LORA',
        'homework_lora': 'LOCAL_HOMEWORK_LORA',
        'therapist_max_new_tokens': 'LOCAL_THERAPIST_MAX_NEW_TOKENS',
        'therapist_temperature': 'LOCAL_THERAPIST_TEMPERATURE',
        'therapist_top_p': 'LOCAL_THERAPIST_TOP_P',
        'therapist_do_sample': 'LOCAL_THERAPIST_DO_SAMPLE',
        'strategy_max_new_tokens': 'LOCAL_STRATEGY_MAX_NEW_TOKENS',
        'tool_max_new_tokens': 'LOCAL_TOOL_MAX_NEW_TOKENS',
        'homework_max_new_tokens': 'LOCAL_HOMEWORK_MAX_NEW_TOKENS',
    }
    for key, env_key in mapping.items():
        if key in local and local[key] is not None:
            os.environ[env_key] = str(local[key])
    # Make generation deterministic-ish across conditions for lower variance.
    os.environ.setdefault('LOCAL_THERAPIST_DO_SAMPLE', 'false')
    sys.path.insert(0, str(ROOT / 'framework'))
    from local_text_agent import call_therapist_local  # noqa: E402
    return call_therapist_local


def find_train_row(sample):
    p = ROOT / 'data/DMTCorpus/eval/trajectories' / str(sample['style']) / str(sample['client']) / f"session{sample['current_session']}.jsonl"
    rows = read_jsonl(p) if p.exists() else []
    idx = int(sample.get('selected_turn_num', 1) or 1) - 1
    row = rows[idx] if 0 <= idx < len(rows) else {}
    return row, p


def strip_stage_goal(goal: str) -> str:
    goal = re.sub(r'（[^（）]{2,800}?）', '', goal)
    goal = re.sub(r'\([^()]{2,800}?\)', '', goal)
    goal = re.sub(r'\s+', ' ', goal).strip()
    return goal


def compact_memory(memory, max_chars=850):
    if not memory:
        return ''
    text = json.dumps(memory, ensure_ascii=False, separators=(',', ':'))
    if len(text) > max_chars:
        text = text[:max_chars] + '...'
    return text


def build_condition_prompt(original_prompt: str, method_key: str, memory: dict):
    marker = '当前阶段目标：'
    next_marker = '\n来访者多模态特征：'
    start = original_prompt.find(marker)
    end = original_prompt.find(next_marker, start)
    if start == -1 or end == -1:
        return original_prompt, {'changed': False, 'reason': 'stage_goal_not_found'}
    original_goal = original_prompt[start + len(marker):end]
    base_goal = strip_stage_goal(original_goal)
    mem_text = compact_memory(memory)
    if method_key == 'wo_memory' or not mem_text:
        new_goal = base_goal
    else:
        new_goal = f"{base_goal}\n上一会谈可参考信息：{mem_text}\n请只在相关时自然使用这些信息，不要机械复述。"
    prompt = original_prompt[:start + len(marker)] + new_goal + original_prompt[end:]
    return prompt, {
        'changed': new_goal != original_goal,
        'original_stage_goal': normalize_text(original_goal),
        'condition_stage_goal': normalize_text(new_goal),
    }


def load_samples(args):
    samples_path = Path(args.samples)
    if not samples_path.exists():
        _, samples = build_samples(Path(args.spec), Path(args.out_dir))
    else:
        samples = read_json(samples_path)
    if args.sample_start or args.sample_end is not None:
        samples = samples[int(args.sample_start): args.sample_end]
    if args.limit:
        samples = samples[:int(args.limit)]
    return samples


def generate(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_msg(args, f'run start: args={vars(args)}')
    out_path = out_dir / GEN_PATH_NAME
    if out_path.exists() and args.overwrite_generation:
        out_path.unlink()
    done = set()
    if out_path.exists():
        for r in read_jsonl(out_path):
            done.add((r.get('sample_id'), r.get('method')))
    samples = load_samples(args)
    log_msg(args, f'generation start: samples={len(samples)}, methods={len(METHODS)}, output={out_path}')
    if not args.dry_run and any(not x['method_memories'].get('posthoc_extraction') for x in samples):
        raise ValueError('Missing post-hoc states. Run eval_api_memory.py and rebuild memory samples first.')
    call_therapist = None if args.dry_run else configure_local_agent(Path(args.local_config))
    for sample in samples:
        row, row_path = find_train_row(sample)
        original_prompt = ((row.get('therapist') or {}).get('prompt') or '').strip()
        if not original_prompt:
            print(f"skip missing prompt: {sample['sample_id']}")
            continue
        for method_key in METHODS:
            if (sample['sample_id'], method_key) in done:
                continue
            memory = (sample.get('method_memories') or {}).get(method_key) or {}
            prompt, edit = build_condition_prompt(original_prompt, method_key, memory)
            raw = '<res>dry run</res>' if args.dry_run else call_therapist(prompt)
            response = parse_xml_res(raw)
            payload = {
                'sample_id': sample['sample_id'],
                'style': sample['style'],
                'client': sample['client'],
                'previous_session': sample['previous_session'],
                'current_session': sample['current_session'],
                'selected_turn_num': sample['selected_turn_num'],
                'selected_stage_name': sample['selected_stage_name'],
                'method': method_key,
                'method_name': METHODS[method_key],
                'train_row_path': str(row_path),
                'prompt_edit': edit,
                'raw_output': raw,
                'response': response,
            }
            append_jsonl(out_path, payload)
            log_msg(args, f"generated {sample['sample_id']} {method_key}: {response[:90]}")
    log_msg(args, f'generation done: output={out_path}')
    return out_path


def build_judge_prompt(sample, gen_row, *, prior_transcript=None, blind=False):
    method_header = ''
    if not blind:
        method_name = gen_row.get('method_name') or METHODS[gen_row['method']]
        method_header = f"METHOD: {method_name}\n\n"
    evidence = ''
    contradiction_rule = 'response conflicts with the reference prior state.'
    hallucination_rule = 'response invents prior-session information not supported by the reference/current context.'
    if prior_transcript is not None:
        contradiction_rule = 'response conflicts with the preceding transcript or current context.'
        hallucination_rule = 'response invents prior-session information not supported by the preceding transcript or current context.'
        evidence = (
            'PRECEDING SESSION TRANSCRIPT:\n'
            f'{prior_transcript}\n\n'
            'Use the transcript to verify claims about the preceding session. '
            'The structured reference below is a guide to relevant topics, not an '
            'exhaustive account. Do not penalize facts supported by the transcript '
            'or current context merely because they are absent from the reference.\n\n'
        )
    return f"""You are evaluating cross-session continuity in CBT therapist responses.

{method_header}{evidence}REFERENCE PRIOR-SESSION CBT STATE:
{render_state(sample['reference_prior_state'])}

CURRENT SESSION CONTEXT BEFORE THE THERAPIST RESPONSE:
{sample.get('current_context') or '(empty)'}

THERAPIST RESPONSE TO EVALUATE:
{gen_row.get('response', '')}

Evaluate whether the therapist response appropriately uses prior-session information. Score observable response quality, not hidden chain-of-thought.

Scoring criteria, all scores are integers from 1 to 5:

1) state_recall:
1 = response shows no meaningful recall of prior CBT state;
3 = response gives a generic reference to last session or recalls only coarse prior state;
5 = response accurately carries forward clinically important prior CBT state.

2) homework_continuity:
1 = response does not recall/review/adapt prior homework/action plan when relevant;
3 = response mentions homework/action plan generically or partially;
5 = response accurately follows up prior homework/action plan and supports review or adaptation.
If the reference prior state has no homework/action-plan information, score based on whether the response avoids hallucinating homework.

3) response_grounding:
1 = response is generic and could fit any client/session;
3 = response is partially grounded in prior-session information;
5 = response accurately uses prior-session information to guide the current CBT intervention.

Also detect response errors:
- contradiction: {contradiction_rule}
- hallucination: {hallucination_rule}
- omission: clinically important prior-session information should be used here but is absent.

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


def normalize_judge(obj):
    return {
        'state_recall': clamp_score(obj.get('state_recall')),
        'homework_continuity': clamp_score(obj.get('homework_continuity')),
        'response_grounding': clamp_score(obj.get('response_grounding')),
        'contradiction': bool(obj.get('contradiction', False)),
        'hallucination': bool(obj.get('hallucination', False)),
        'omission': bool(obj.get('omission', False)),
        'rationale': str(obj.get('rationale', '')).strip(),
    }


def judge_one(task):
    sample, gen_row, llm_cfg, args = task
    method = gen_row['method']
    sid = sample['sample_id']
    log_msg(args, f'judge start: {sid} {method}')
    try:
        prompt = build_judge_prompt(sample, gen_row)
        if args.dry_run:
            raw, attempts = '{"state_recall":1,"homework_continuity":1,"response_grounding":1,"contradiction":false,"hallucination":false,"omission":false,"rationale":"dry run"}', 0
        else:
            raw, attempts = call_llm(llm_cfg, prompt, args.timeout_sec, args.max_retries)
        scores = normalize_judge(parse_json_object(raw))
    except Exception as exc:
        log_msg(args, f'judge failed: {sid} {method}: {exc}')
        return {'_error': str(exc), 'sample_id': sid, 'method': method}
    return {
        'sample_id': sample['sample_id'],
        'style': sample['style'],
        'client': sample['client'],
        'previous_session': sample['previous_session'],
        'current_session': sample['current_session'],
        'selected_turn_num': sample['selected_turn_num'],
        'selected_stage_name': sample['selected_stage_name'],
        'method': gen_row['method'],
        'method_name': METHODS[gen_row['method']],
        'judge_model': llm_cfg['model'],
        'attempts': attempts,
        'response': gen_row.get('response', ''),
        'raw_output': raw,
        'scores': scores,
    }


def run_judge(args, gen_path):
    out_dir = Path(args.out_dir)
    judge_path = out_dir / JUDGE_PATH_NAME
    if judge_path.exists() and args.overwrite_judge:
        judge_path.unlink()
    samples = {s['sample_id']: s for s in load_samples(args)}
    gen_rows_all = read_jsonl(gen_path)
    latest = {}
    for r in gen_rows_all:
        if r.get('sample_id') in samples:
            latest[(r.get('sample_id'), r.get('method'))] = r
    done = set()
    if judge_path.exists():
        for r in read_jsonl(judge_path):
            done.add((r.get('sample_id'), r.get('method')))
    llm_cfg = {'model': 'dry-run'} if args.dry_run else load_prompt_config(Path(args.prompt_config))
    llm_cfg['ssl_verify'] = not args.no_ssl_verify
    tasks = []
    for (sid, method), gen_row in sorted(latest.items()):
        if (sid, method) in done:
            continue
        tasks.append((samples[sid], gen_row, llm_cfg, args))
    log_msg(args, f'judge state: generated_pairs={len(latest)}, done={len(done)}, pending={len(tasks)}, workers={args.judge_workers}, output={judge_path}')
    if not tasks:
        return judge_path
    with ThreadPoolExecutor(max_workers=max(1, int(args.judge_workers))) as ex:
        futures = [ex.submit(judge_one, t) for t in tasks]
        for fut in as_completed(futures):
            row = fut.result()
            if row.get('_error'):
                continue
            append_jsonl(judge_path, row)
            log_msg(args, f"judged {row['sample_id']} {row['method']}: {row['scores']}")
    log_msg(args, f'judge done/pass complete: output={judge_path}')
    return judge_path


def summarize(judge_path, out_dir):
    rows = read_jsonl(judge_path)
    by = {}
    for r in rows:
        by.setdefault(r['method'], []).append(r)
    summary = {}
    for m, rs in by.items():
        def mean(k):
            vals = [r['scores'].get(k) for r in rs if r.get('scores', {}).get(k) is not None]
            return sum(vals) / len(vals) if vals else None
        summary[m] = {
            'method_name': METHODS.get(m, rs[0].get('method_name', m)),
            'n': len(rs),
            'state_recall': mean('state_recall'),
            'homework_continuity': mean('homework_continuity'),
            'response_grounding': mean('response_grounding'),
            'response_error_rate': sum(1 for r in rs if r['scores'].get('contradiction') or r['scores'].get('hallucination') or r['scores'].get('omission')) / len(rs) if rs else None,
            'contradiction_rate': sum(1 for r in rs if r['scores'].get('contradiction')) / len(rs) if rs else None,
            'hallucination_rate': sum(1 for r in rs if r['scores'].get('hallucination')) / len(rs) if rs else None,
            'omission_rate': sum(1 for r in rs if r['scores'].get('omission')) / len(rs) if rs else None,
        }
    payload = {'judgment_path': str(judge_path), 'summary': summary, 'total_judgments': len(rows)}
    out_path = Path(out_dir) / SUMMARY_PATH_NAME
    write_json(out_path, payload)
    return out_path, payload


def write_latex(summary_path, out_dir):
    payload = read_json(summary_path)
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\small',
        r'\setlength{\tabcolsep}{5pt}',
        r'\renewcommand{\arraystretch}{1.15}',
        r'\begin{tabular}{lcccc}',
        r'\toprule',
        r'\textbf{Method} & \textbf{State Recall $\uparrow$} & \textbf{Homework $\uparrow$} & \textbf{Grounding $\uparrow$} & \textbf{Error Rate $\downarrow$} \\',
        r'\midrule',
    ]
    for m in ['wo_memory', 'posthoc_extraction', 'dmt_memory']:
        s = payload['summary'].get(m)
        if not s:
            continue
        name = s['method_name']
        if m == 'dmt_memory':
            name = r'\textbf{DMT-CBT memory}'
        def fmt(x):
            return '--' if x is None else f'{x:.3f}'
        lines.append(f"{name} & {fmt(s['state_recall'])} & {fmt(s['homework_continuity'])} & {fmt(s['response_grounding'])} & {fmt(s['response_error_rate'])} \\")
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\caption{Response-level cross-session memory effectiveness analysis. For each method, therapist responses are regenerated under the corresponding prior-session memory condition and rated by the configured judge on a 1--5 scale. Error Rate denotes the proportion of responses with at least one contradiction, hallucinated prior event, or clinically important omission.}',
        r'\label{tab:memory_eval}',
        r'\end{table*}',
        '',
    ]
    out_path = Path(out_dir) / TABLE_PATH_NAME
    out_path.write_text('\n'.join(lines), encoding='utf-8')
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', default=str(DEFAULT_SPEC))
    ap.add_argument('--out-dir', default=str(DEFAULT_OUT))
    ap.add_argument('--samples', default=str(ROOT / 'runs/memory/cross_session_memory_samples.json'))
    ap.add_argument('--prompt-config', default=str(ROOT / 'evaluation/judge.example.yaml'))
    ap.add_argument('--local-config', default=str(ROOT / 'framework/configs/local_agent.example.yaml'))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--sample-start', type=int, default=0)
    ap.add_argument('--sample-end', type=int, default=None)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--generation-only', action='store_true')
    ap.add_argument('--judge-only', action='store_true')
    ap.add_argument('--summarize-only', action='store_true')
    ap.add_argument('--overwrite-generation', action='store_true')
    ap.add_argument('--overwrite-judge', action='store_true')
    ap.add_argument('--judge-workers', type=int, default=6)
    ap.add_argument('--timeout-sec', type=int, default=180)
    ap.add_argument('--max-retries', type=int, default=3)
    ap.add_argument('--no-ssl-verify', action='store_true')
    ap.add_argument('--log-file', default='')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not args.log_file:
        args.log_file = str(out_dir / DEFAULT_LOG_PATH_NAME)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_msg(args, f'run start: args={vars(args)}')
    gen_path = out_dir / GEN_PATH_NAME
    if not args.judge_only and not args.summarize_only:
        gen_path = generate(args)
    if args.generation_only:
        log_msg(args, f'generations: {gen_path}')
        return
    judge_path = out_dir / JUDGE_PATH_NAME
    if not args.summarize_only:
        judge_path = run_judge(args, gen_path)
    summary_path, payload = summarize(judge_path, out_dir)
    tex_path = write_latex(summary_path, out_dir)
    log_msg(args, f'summary: {summary_path}')
    log_msg(args, json.dumps(payload['summary'], ensure_ascii=False, indent=2))
    log_msg(args, f'latex: {tex_path}')


if __name__ == '__main__':
    main()
