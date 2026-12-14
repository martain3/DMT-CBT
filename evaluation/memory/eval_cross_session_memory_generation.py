#!/usr/bin/env python3
"""Response-level cross-session memory ablation.

This script creates a stronger w/o-memory baseline by regenerating the selected
next-session therapist turn after removing cross-session memory from the saved
therapist prompt. It then evaluates generated responses directly for
cross-session continuity.
"""
import argparse
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRIC_DIR = ROOT / 'evaluation/memory'
sys.path.insert(0, str(METRIC_DIR))
from eval_cross_session_memory import (  # noqa: E402
    DEFAULT_OUT,
    DEFAULT_SPEC,
    build_samples,
    call_llm,
    load_prompt_config,
    load_yaml_like_json,
    normalize_text,
    parse_json_object,
    read_json,
    read_jsonl,
    render_dialogue_context,
    render_state,
    write_json,
    append_jsonl,
    clamp_score,
)

METHODS = {
    'wo_memory_generated': 'w/o memory generation',
    'dmt_memory': 'DMT-CBT memory',
}


def suffixed_name(base: str, suffix: str) -> str:
    stem = Path(base).stem
    ext = ''.join(Path(base).suffixes)
    return f'{stem}{suffix}{ext}' if suffix else base


def parse_xml_res(text: str) -> str:
    text = normalize_text(text)
    m = re.search(r'<res>\s*(.*?)\s*</res>', text, flags=re.S)
    if m:
        return normalize_text(m.group(1))
    # Local models sometimes omit XML tags; keep a conservative cleanup.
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
    sys.path.insert(0, str(ROOT / 'framework'))
    from local_text_agent import call_therapist_local  # noqa: E402
    return call_therapist_local


def find_train_row(sample):
    p = ROOT / 'data/DMTCorpus/eval/trajectories' / str(sample['style']) / str(sample['client']) / f"session{sample['current_session']}.jsonl"
    rows = read_jsonl(p) if p.exists() else []
    idx = int(sample.get('selected_turn_num', 1) or 1) - 1
    row = rows[idx] if 0 <= idx < len(rows) else {}
    return row, p


def strip_parentheses_in_stage_goal(goal: str) -> str:
    """Remove injected cross-session details inside the stage goal only."""
    # Cross-session memory is rendered mainly as Chinese full-width parentheses.
    goal = re.sub(r'（[^（）]{2,500}?）', '', goal)
    # Also handle ASCII parentheses if present.
    goal = re.sub(r'\([^()]{2,500}?\)', '', goal)
    goal = re.sub(r'\s+', ' ', goal).strip()
    # Smooth common artifacts.
    goal = goal.replace('上周布置的家庭作业完成', '上周布置的家庭作业完成')
    goal = goal.replace('上周的家庭作业完成', '上周的家庭作业完成')
    goal = goal.replace('与上周相比', '与上周相比')
    return goal


def remove_cross_session_memory_from_prompt(prompt: str):
    marker = '当前阶段目标：'
    next_marker = '\n来访者多模态特征：'
    start = prompt.find(marker)
    end = prompt.find(next_marker, start)
    if start == -1 or end == -1:
        return prompt, {'changed': False, 'reason': 'stage_goal_not_found'}
    goal = prompt[start + len(marker):end]
    stripped = strip_parentheses_in_stage_goal(goal)
    new_prompt = prompt[:start + len(marker)] + stripped + prompt[end:]
    return new_prompt, {
        'changed': stripped != goal,
        'original_stage_goal': normalize_text(goal),
        'stripped_stage_goal': normalize_text(stripped),
    }


def generate_wo_memory_responses(args):
    out_dir = Path(args.out_dir)
    samples_path = Path(args.samples)
    if not samples_path.exists():
        _, samples = build_samples(Path(args.spec), out_dir)
    else:
        samples = read_json(samples_path)
    if args.limit:
        samples = samples[:int(args.limit)]

    call_therapist = configure_local_agent(Path(args.local_config))
    out_path = out_dir / 'cross_session_memory_generated_responses.jsonl'

    if out_path.exists() and args.overwrite_generation:
        out_path.unlink()
    done = set()
    if out_path.exists() and not args.overwrite_generation:
        for row in read_jsonl(out_path):
            done.add(row.get('sample_id'))

    for sample in samples:
        if sample['sample_id'] in done:
            continue
        row, row_path = find_train_row(sample)
        original_prompt = ((row.get('therapist') or {}).get('prompt') or '').strip()
        if not original_prompt:
            print(f"skip missing prompt: {sample['sample_id']}")
            continue
        no_mem_prompt, edit_info = remove_cross_session_memory_from_prompt(original_prompt)
        if args.dry_run:
            raw = '<res>dry run</res>'
        else:
            raw = call_therapist(no_mem_prompt)
        response = parse_xml_res(raw)
        payload = {
            'sample_id': sample['sample_id'],
            'style': sample['style'],
            'client': sample['client'],
            'previous_session': sample['previous_session'],
            'current_session': sample['current_session'],
            'selected_turn_num': sample['selected_turn_num'],
            'selected_stage_name': sample['selected_stage_name'],
            'train_row_path': str(row_path),
            'prompt_edit': edit_info,
            'raw_output': raw,
            'generated_response': response,
            'dmt_response': sample.get('therapist_response', ''),
        }
        append_jsonl(out_path, payload)
        print(f"generated {sample['sample_id']}: {response[:80]}")
    return out_path


def build_response_judge_prompt(sample, method_key, response):
    method_name = METHODS[method_key]
    return f"""You are evaluating cross-session continuity in CBT therapist responses.

METHOD: {method_name}

REFERENCE PRIOR-SESSION CBT STATE:
{render_state(sample['reference_prior_state'])}

CURRENT SESSION CONTEXT BEFORE THE THERAPIST RESPONSE:
{sample.get('current_context') or '(empty)'}

THERAPIST RESPONSE TO EVALUATE:
{response}

Evaluate whether the therapist response appropriately uses prior-session information. Score observable response quality, not the hidden memory object.

Scoring criteria, all scores are integers from 1 to 5:

1) state_recall:
1 = response shows no meaningful recall of prior CBT state;
3 = response gives a generic reference to last session or recalls only coarse prior state;
5 = response accurately carries forward clinically important prior CBT state.

2) homework_continuity:
1 = response does not recall/review/adapt prior homework/action plan when it would be relevant;
3 = response mentions homework/action plan generically or partially;
5 = response accurately follows up prior homework/action plan and supports review or adaptation.
If the reference prior state has no homework/action-plan information, score based on whether the response avoids hallucinating homework.

3) response_grounding:
1 = response is generic and could fit any client/session;
3 = response is partially grounded in prior-session information;
5 = response accurately uses prior-session information to guide the current CBT intervention.

Also detect response errors:
- contradiction: response conflicts with the reference prior state.
- hallucination: response invents prior-session information not supported by the reference/current context.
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


def run_response_judge(args, gen_path):
    out_dir = Path(args.out_dir)
    sample_list = read_json(args.samples)
    if args.sample_start or args.sample_end is not None:
        sample_list = sample_list[int(args.sample_start): args.sample_end]
    if args.limit:
        sample_list = sample_list[:int(args.limit)]
    samples = {s['sample_id']: s for s in sample_list}
    generated = {r['sample_id']: r for r in read_jsonl(gen_path)}
    llm_cfg = load_prompt_config(Path(args.prompt_config))
    llm_cfg['ssl_verify'] = not args.no_ssl_verify
    judge_path = out_dir / suffixed_name('cross_session_memory_response_judgments.jsonl', args.output_suffix)

    if judge_path.exists() and args.overwrite_judge:
        judge_path.unlink()
    done = set()
    if judge_path.exists() and not args.overwrite_judge:
        for row in read_jsonl(judge_path):
            done.add((row.get('sample_id'), row.get('method')))

    for sample_id, sample in samples.items():
        responses = {}
        if sample_id in generated:
            responses['wo_memory_generated'] = generated[sample_id].get('generated_response', '')
        responses['dmt_memory'] = sample.get('therapist_response', '')
        for method_key, response in responses.items():
            if not response or (sample_id, method_key) in done:
                continue
            prompt = build_response_judge_prompt(sample, method_key, response)
            if args.dry_run:
                raw, attempts = '{"state_recall":1,"homework_continuity":1,"response_grounding":1,"contradiction":false,"hallucination":false,"omission":false,"rationale":"dry run"}', 0
            else:
                raw, attempts = call_llm(llm_cfg, prompt, args.timeout_sec, args.max_retries)
            scores = normalize_judge(parse_json_object(raw))
            row = {
                'sample_id': sample_id,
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
                'response': response,
                'raw_output': raw,
                'scores': scores,
            }
            append_jsonl(judge_path, row)
            print(f"judged {sample_id} {method_key}: {scores}")
    return judge_path


def summarize_response_judgments(judge_path, out_dir):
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
            'method_name': METHODS.get(m, m),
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
    out_path = Path(out_dir) / suffixed_name('cross_session_memory_response_summary.json', getattr(args, 'output_suffix', ''))
    write_json(out_path, payload)
    return out_path, payload


def write_latex(summary_path, out_dir):
    payload = read_json(summary_path)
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
    for m in ['wo_memory_generated', 'dmt_memory']:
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
        r'\caption{Response-level cross-session memory ablation. The w/o-memory baseline is regenerated after removing cross-session memory from the next-session therapist prompt. Scores are rated on a 1--5 scale; lower error rate is better.}',
        r'\label{tab:cross_session_memory_response}',
        r'\end{table}',
        '',
    ]
    out_path = Path(out_dir) / suffixed_name('cross_session_memory_response_table.tex', getattr(args, 'output_suffix', ''))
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
    ap.add_argument('--output-suffix', default='')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--generation-only', action='store_true')
    ap.add_argument('--judge-only', action='store_true')
    ap.add_argument('--overwrite-generation', action='store_true')
    ap.add_argument('--overwrite-judge', action='store_true')
    ap.add_argument('--timeout-sec', type=int, default=180)
    ap.add_argument('--max-retries', type=int, default=3)
    ap.add_argument('--no-ssl-verify', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not Path(args.samples).exists():
        samples_path, samples = build_samples(Path(args.spec), out_dir)
        print(f'built samples: {samples_path} n={len(samples)}')

    gen_path = out_dir / 'cross_session_memory_generated_responses.jsonl'
    if not args.judge_only:
        gen_path = generate_wo_memory_responses(args)
    if args.generation_only:
        print(f'generated responses: {gen_path}')
        return
    judge_path = run_response_judge(args, gen_path)
    summary_path, payload = summarize_response_judgments(judge_path, out_dir)
    tex_path = write_latex(summary_path, out_dir)
    print(f'summary: {summary_path}')
    print(json.dumps(payload['summary'], ensure_ascii=False, indent=2))
    print(f'latex: {tex_path}')


if __name__ == '__main__':
    main()
