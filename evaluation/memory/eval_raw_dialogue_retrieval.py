#!/usr/bin/env python3
"""Evaluate Top-3 previous-session retrieval with the original therapist backbone."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import eval_cross_session_memory_response_full as full


RAW = 'raw_dialogue_retrieval'
METHODS = {**full.METHODS, RAW: 'Raw-dialogue retrieval'}
ALL_CONDITIONS = ('wo_memory', RAW, 'posthoc_extraction', 'dmt_memory')
DEFAULT_SAMPLES = full.ROOT / 'runs/memory/cross_session_memory_samples.json'
DEFAULT_CONFIG = full.ROOT / 'evaluation/judge.example.yaml'
DEFAULT_BGE = Path('models/embedding')
LOCAL_CONFIG = full.ROOT / 'framework/configs/local_agent.example.yaml'
QUERY_PREFIX = '为这个句子生成表示以用于检索相关文章：'
SCORE_KEYS = ('state_recall', 'homework_continuity', 'response_grounding')
ERROR_KEYS = ('contradiction', 'hallucination', 'omission')
MEMORY_TOKENS = 768


def previous_exchanges(sample):
    current = full.ROOT / sample['current_dialogue_path']
    path = current.with_name(f"session{sample['previous_session']}.json")
    exchanges = []
    therapist = ''
    for message in full.read_json(path):
        role = message.get('role')
        content = full.normalize_text(message.get('content', ''))
        if role == 'assistant':
            therapist = content
        elif role == 'user':
            if therapist and content:
                exchanges.append(f'Therapist: {therapist}\nClient: {content}')
            therapist = ''
    if len(exchanges) < 3:
        raise ValueError(f'Fewer than three complete exchanges in {path}')
    return path, exchanges


def load_inputs(args):
    samples = full.read_json(args.samples)
    samples = [
        s for s in samples
        if not args.all_conditions or (s['method_memories']['posthoc_extraction'] and s['method_memories']['dmt_memory'])
    ]
    print(f'Selected {len(samples)} eligible transitions.', flush=True)
    if args.limit:
        samples = samples[:args.limit]
    inputs = {}
    for sample in samples:
        sid = sample['sample_id']
        row, path = full.find_train_row(sample)
        prompt = (row.get('therapist') or {}).get('prompt', '')
        marker = '当前阶段目标：'
        before, found, rest = prompt.partition(marker)
        old_goal, end, after = rest.partition('\n来访者多模态特征：')
        if not found or not end:
            raise ValueError(f'Could not isolate the stage goal for {sid} in {path}')
        goal = full.strip_stage_goal(old_goal)
        query = '\n'.join(part for part in (sample.get('current_context', ''), goal) if part.strip())
        previous, exchanges = previous_exchanges(sample)
        inputs[sid] = {
            'sample': sample,
            'prompt_before': before + marker + goal,
            'prompt_after': end + after,
            'query': query,
            'transcript_path': str(previous),
            'exchanges': exchanges,
        }
    if not inputs:
        raise ValueError('No eligible transitions')
    return inputs


def retrieve(args, inputs, path):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    records = {row['sample_id']: row for row in full.read_jsonl(path)}
    pending = [(sid, item) for sid, item in inputs.items() if sid not in records]
    if not pending:
        return records
    tokenizer = AutoTokenizer.from_pretrained(args.embedding_model, local_files_only=True)
    device = torch.device(args.embedding_device)
    if device.type == 'cpu':
        torch.set_num_threads(min(8, torch.get_num_threads()))
    model = AutoModel.from_pretrained(args.embedding_model, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def embed(texts):
        vectors = []
        for offset in range(0, len(texts), 16):
            tokens = tokenizer(
                texts[offset:offset + 16], padding=True, truncation=True,
                max_length=512, return_tensors='pt',
            ).to(device)
            vectors.append(F.normalize(model(**tokens).last_hidden_state[:, 0].float()).cpu())
        return torch.cat(vectors)

    query_vectors = embed([QUERY_PREFIX + item['query'] for _, item in pending])
    for (sid, item), query in zip(pending, query_vectors):
        scores = (embed(item['exchanges']) @ query).tolist()
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:3]
        selected = sorted(ranked)
        row = {
            'sample_id': sid,
            'query': item['query'],
            'transcript_path': item['transcript_path'],
            'candidate_count': len(scores),
            'selected': [
                {'exchange_index': i + 1, 'similarity': scores[i], 'text': item['exchanges'][i]}
                for i in selected
            ],
        }
        full.append_jsonl(path, row)
        records[sid] = row
        print(f'Retrieved {sid}: {[i + 1 for i in selected]}', flush=True)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return records


def generate(args, inputs, retrieval, methods, path):
    from transformers import AutoTokenizer

    config = full.load_yaml_like_json(args.local_config)['local_agent']
    tokenizer = AutoTokenizer.from_pretrained(config['base_model'], local_files_only=True)

    def fits(text):
        return len(tokenizer.encode(text, add_special_tokens=False)) <= MEMORY_TOKENS

    done = {(row['sample_id'], row['method']) for row in full.read_jsonl(path)}
    pending = []
    for sid, item in inputs.items():
        for method in methods:
            if (sid, method) in done:
                continue
            memory = ''
            if method == RAW:
                memory = '\n\n'.join(row['text'] for row in retrieval[sid]['selected'])
                if not fits(memory):
                    raise ValueError(f'Top-3 exchanges exceed the memory token limit for {sid}')
            elif method != 'wo_memory':
                state = item['sample']['method_memories'][method]
                memory = json.dumps(state, ensure_ascii=False, separators=(',', ':'))
                if not fits(memory):
                    tokens = tokenizer.encode(memory, add_special_tokens=False)[:MEMORY_TOKENS]
                    memory = tokenizer.decode(tokens, skip_special_tokens=True)
            prompt = item['prompt_before']
            if memory:
                prompt += f'\n上一会谈可参考信息：{memory}\n请只在相关时自然使用这些信息，不要机械复述。'
            prompt += item['prompt_after']
            pending.append((sid, method, item['query'], memory, prompt))

    if not pending:
        return
    import torch
    device = args.therapist_device
    if device == 'auto':
        devices = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        device = f'cuda:{max(range(len(devices)), key=devices.__getitem__)}' if devices and max(devices) >= 18 * 2**30 else 'cpu'
    if device == 'cpu':
        torch.set_num_threads(min(8, torch.get_num_threads()))
    call_therapist = full.configure_local_agent(args.local_config)
    os.environ['LOCAL_AGENT_DEVICE'] = device
    os.environ['LOCAL_THERAPIST_DO_SAMPLE'] = 'false'
    print(f'Generating with the original therapist checkpoint on {device}.', flush=True)
    for sid, method, query, memory, prompt in pending:
        raw = call_therapist(prompt)
        response = full.parse_xml_res(raw)
        if not response or response == '（治疗师回复）':
            raise ValueError(f'Empty therapist response for {sid} {method}')
        full.append_jsonl(path, {
            'sample_id': sid, 'method': method, 'method_name': METHODS[method],
            'query': query, 'memory': memory, 'response': response, 'raw_output': raw,
        })
        print(f'Generated {sid} {method}', flush=True)


def judge(args, cfg, inputs, gen_path, judge_path):
    from openai import OpenAI

    client = OpenAI(
        api_key=cfg['api_key'], base_url=cfg['base_url'],
        timeout=args.timeout_sec, max_retries=0,
    )
    done = {(row['sample_id'], row['method']) for row in full.read_jsonl(judge_path)}
    pending = [
        row for row in full.read_jsonl(gen_path)
        if (row['sample_id'], row['method']) not in done
    ]
    request_options = cfg.get('request_options', {})

    def score(row):
        sid, method = row['sample_id'], row['method']
        sample = inputs[sid]['sample']
        prompt = full.build_judge_prompt(sample, row)
        for attempt in range(1, args.attempts + 1):
            try:
                result = client.chat.completions.create(
                    model=cfg['model'], messages=[{'role': 'user', 'content': prompt}],
                    temperature=0, max_tokens=512, **request_options,
                )
                raw = result.choices[0].message.content or ''
                scores = full.parse_json_object(raw)
                if not all(type(scores.get(key)) is int and 1 <= scores[key] <= 5 for key in SCORE_KEYS):
                    raise ValueError('Invalid judge score')
                if not all(type(scores.get(key)) is bool for key in ERROR_KEYS):
                    raise ValueError('Invalid judge error flag')
                return {
                    'sample_id': sid, 'client': sample['client'], 'style': sample['style'],
                    'method': method, 'method_name': METHODS[method], 'judge_model': result.model,
                    'attempts': attempt, 'response': row['response'], 'raw_output': raw,
                    'scores': full.normalize_judge(scores),
                }
            except Exception as exc:
                status = getattr(exc, 'status_code', None)
                print(f'Judge {sid} {method} attempt {attempt}: {type(exc).__name__} (HTTP {status})', flush=True)
                if status in (400, 401, 403, 404) or attempt == args.attempts:
                    return None
                time.sleep(5)
        return None

    print(f'Judgments: {len(done)} saved, {len(pending)} pending.', flush=True)
    missing = 0
    with ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
        for future in as_completed([pool.submit(score, row) for row in pending]):
            result = future.result()
            if result is None:
                missing += 1
                continue
            full.append_jsonl(judge_path, result)
            print(f"Judged {result['sample_id']} {result['method']}", flush=True)
    summary_path, _ = full.summarize(judge_path, args.out_dir)
    print(f'Summary: {summary_path}', flush=True)
    if missing:
        raise SystemExit(f'{missing} judgments are missing. Rerun the same command to retry them.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--samples', type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument('--prompt-config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--local-config', type=Path, default=LOCAL_CONFIG)
    parser.add_argument('--embedding-model', type=Path, default=DEFAULT_BGE)
    parser.add_argument('--embedding-device', default='cpu')
    parser.add_argument('--therapist-device', default='auto')
    parser.add_argument('--all-conditions', action='store_true')
    parser.add_argument('--retrieve-only', action='store_true')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--judge-workers', type=int, default=4)
    parser.add_argument('--timeout-sec', type=int, default=120)
    parser.add_argument('--attempts', type=int, default=3)
    args = parser.parse_args()

    inputs = load_inputs(args)
    methods = ALL_CONDITIONS if args.all_conditions else (RAW,)
    cfg = {} if args.retrieve_only else full.load_prompt_config(args.prompt_config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    score_prompt_hashes = {
        sid: {
            method: hashlib.sha256(
                full.build_judge_prompt(
                    item['sample'], {'method': method, 'method_name': METHODS[method], 'response': ''},
                ).encode('utf-8')
            ).hexdigest()
            for method in methods
        }
        for sid, item in inputs.items()
    }
    run_config = {
        'sample_ids': list(inputs), 'methods': list(methods),
        'score_prompt_protocol': 'original_response_level',
        'score_prompt_hashes': score_prompt_hashes,
        'embedding_model': str(args.embedding_model), 'top_k': 3,
        'therapist_config': str(args.local_config), 'do_sample': False,
        'memory_tokens': MEMORY_TOKENS,
        'judge_fingerprint': hashlib.sha256(json.dumps([cfg.get('model'), cfg.get('base_url')]).encode()).hexdigest(),
    }
    manifest = args.out_dir / 'run_config.json'
    if manifest.exists() and full.read_json(manifest) != run_config:
        raise SystemExit('Output directory contains a different experiment. Choose a new --out-dir.')
    if not manifest.exists():
        full.write_json(manifest, run_config)
    retrieval = retrieve(args, inputs, args.out_dir / 'retrieved_exchanges.jsonl')
    if args.retrieve_only:
        return
    gen_path = args.out_dir / full.GEN_PATH_NAME
    generate(args, inputs, retrieval, methods, gen_path)
    judge(args, cfg, inputs, gen_path, args.out_dir / full.JUDGE_PATH_NAME)


if __name__ == '__main__':
    main()
