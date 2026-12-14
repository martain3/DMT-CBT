#!/usr/bin/env python3
"""Evaluate therapist responses to verbal/nonverbal incongruence.

The script builds 30 sampled incongruence cases for each method
(`our`, `mirror`, and `m2cosc`), computes a BGE-based cue-response
semantic similarity score, and optionally judges response quality with
the configured judge.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


if __package__:
    from .candidates import baseline_candidates, dmt_candidates
else:
    from candidates import baseline_candidates, dmt_candidates

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs/incongruence"
CONFIG = ROOT / "evaluation/judge.example.yaml"
DEFAULT_EMBEDDING_MODEL = Path("models/embedding/")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dedupe_by_id(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for row in rows:
        row_id = row.get("id")
        if row_id in seen:
            continue
        seen.add(row_id)
        out.append(row)
    return out


def stable_id(*parts: Any) -> str:
    text = "::".join(str(x) for x in parts)
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def normalize_our_case(x: Dict[str, Any]) -> Dict[str, Any]:
    cue = (
        f"原始文本情绪: {x.get('raw_emo', '')}; "
        f"非语言/视觉情绪: {x.get('chosen_emo', '')}; "
        f"非语言动作: {x.get('chosen_act', '')}; "
        f"不一致强度: {x.get('strength', '')}."
    )
    return {
        "id": stable_id("our", x.get("path"), x.get("turn_num"), x.get("therapist_after")),
        "method": "our",
        "style": x.get("style"),
        "client": x.get("client"),
        "session": x.get("session"),
        "turn": x.get("turn_num"),
        "phase": x.get("phase"),
        "stage_name": x.get("stage_name"),
        "confidence": "true_trigger",
        "raw_emotion": x.get("raw_emo"),
        "visual_emotion": x.get("chosen_emo"),
        "visual_cue": cue,
        "client_text": x.get("client_text", ""),
        "previous_therapist": x.get("therapist_before", ""),
        "therapist_response": x.get("therapist_after", ""),
        "source_path": x.get("path", ""),
        "source_meta": x,
    }


def normalize_model_multi_case(x: Dict[str, Any]) -> Dict[str, Any]:
    method = x.get("model")
    cue = x.get("visual_cue") or f"视觉情绪: {x.get('visual_emotion', '')}"
    return {
        "id": stable_id(method, x.get("path"), x.get("turn_index"), x.get("next_therapist")),
        "method": method,
        "style": x.get("style"),
        "client": x.get("client"),
        "session": x.get("session"),
        "turn": x.get("turn_index"),
        "phase": None,
        "stage_name": None,
        "confidence": x.get("confidence"),
        "raw_emotion": x.get("text_polarity"),
        "visual_emotion": x.get("visual_emotion"),
        "visual_cue": cue,
        "client_text": x.get("client_text", ""),
        "previous_therapist": x.get("previous_therapist", ""),
        "therapist_response": x.get("next_therapist", ""),
        "source_path": x.get("path", ""),
        "source_meta": x,
    }


def build_samples(seed: int, per_method: int, min_confidence: str) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rank = {"low": 0, "medium": 1, "high": 2, "true_trigger": 3}
    min_rank = rank[min_confidence]

    pools: Dict[str, List[Dict[str, Any]]] = {"our": [], "mirror": [], "m2cosc": []}
    pools["our"] = [normalize_our_case(x) for x in dmt_candidates()]

    for x in baseline_candidates():
        method = x.get("model")
        if method in ("mirror", "m2cosc") and rank.get(x.get("confidence", "low"), 0) >= min_rank:
            pools[method].append(normalize_model_multi_case(x))

    samples: List[Dict[str, Any]] = []
    for method in ("our", "mirror", "m2cosc"):
        pool = pools[method]
        if len(pool) < per_method:
            raise RuntimeError(f"Not enough samples for {method}: {len(pool)} < {per_method}")
        chosen = rng.sample(pool, per_method)
        for i, row in enumerate(chosen, start=1):
            row["sample_index"] = i
            samples.append(row)

    return samples


def keyword_auto_metrics(row: Dict[str, Any]) -> Dict[str, Any]:
    response = row.get("therapist_response", "")
    nonverbal_words = [
        "表情", "眼神", "动作", "身体", "姿态", "皱眉", "低头", "回避", "紧绷",
        "看起来", "注意到", "似乎", "好像", "expression", "eyes", "face",
        "body", "posture", "look", "notice", "seem", "appears",
    ]
    cautious_words = [
        "似乎", "好像", "可能", "是不是", "不确定", "我想确认", "可以说说",
        "愿意谈谈", "maybe", "perhaps", "seem", "appears", "could", "might",
        "would you", "can you tell", "I wonder",
    ]
    cbt_words = [
        "自动思维", "想法", "情绪", "情境", "行为", "信念", "证据", "目标", "作业",
        "thought", "emotion", "feeling", "situation", "behavior", "belief",
        "evidence", "goal", "homework",
    ]
    low = response.lower()
    return {
        "explicit_nonverbal_keyword": int(any(w.lower() in low for w in nonverbal_words)),
        "cautious_keyword": int(any(w.lower() in low for w in cautious_words)),
        "cbt_keyword": int(any(w.lower() in low for w in cbt_words)),
    }


def mean_pool(last_hidden_state, attention_mask):
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    return torch.sum(last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)


def compute_crss(samples: List[Dict[str, Any]], model_path: Path, batch_size: int) -> List[Dict[str, Any]]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = AutoModel.from_pretrained(str(model_path), trust_remote_code=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    texts: List[str] = []
    use_normalized = any("normalized_cue_zh" in row or "normalized_response_zh" in row for row in samples)
    cue_key = "normalized_cue_zh" if use_normalized else "visual_cue"
    response_key = "normalized_response_zh" if use_normalized else "therapist_response"
    score_key = "ncrss" if use_normalized else "crss"

    for row in samples:
        texts.append(row.get(cue_key, ""))
        texts.append(row.get(response_key, ""))

    embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            output = model(**encoded)
            emb = mean_pool(output.last_hidden_state, encoded["attention_mask"])
            emb = F.normalize(emb, p=2, dim=1)
            embeddings.append(emb.cpu())
    embeddings = torch.cat(embeddings, dim=0)

    out = []
    for i, row in enumerate(samples):
        cue_emb = embeddings[2 * i]
        resp_emb = embeddings[2 * i + 1]
        crss = float(torch.sum(cue_emb * resp_emb).item())
        new_row = dict(row)
        new_row[score_key] = crss
        new_row.update(keyword_auto_metrics(row))
        out.append(new_row)
    return out


NORMALIZE_SYSTEM = """你是严谨的双语文本规范化助手。请把心理咨询评估材料统一规范成中文，不添加新信息。
只输出合法 JSON。"""


def build_normalize_prompt(row: Dict[str, Any]) -> str:
    return f"""请将下面两段文本规范成中文，用于中文 embedding 相似度计算。

要求：
1. 保留原始含义，不扩写、不评价。
2. 将英文情绪词和面部动作标签翻译为自然中文。
3. 如果治疗师回复已是中文，只做轻微规范化，不改变内容。
4. 如果治疗师回复为空，normalized_response_zh 输出空字符串。

非语言线索：
{row.get('visual_cue', '')}

治疗师回复：
{row.get('therapist_response', '')}

输出 JSON：
{{
  "normalized_cue_zh": "...",
  "normalized_response_zh": "..."
}}"""


def call_openai_normalize(row: Dict[str, Any], model: str, api_key: str, base_url: str, timeout: int, retries: int) -> Dict[str, str]:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": NORMALIZE_SYSTEM},
                    {"role": "user", "content": build_normalize_prompt(row)},
                ],
                temperature=0,
                max_tokens=768,
            )
            parsed = extract_json_object(resp.choices[0].message.content or "")
            return {
                "normalized_cue_zh": str(parsed.get("normalized_cue_zh", "")).strip(),
                "normalized_response_zh": str(parsed.get("normalized_response_zh", "")).strip(),
                "normalization_model": model,
            }
        except Exception as err:  # pragma: no cover - network/API dependent
            last_err = err
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"Normalize failed for {row.get('id')}: {last_err}")


def normalize_samples_to_zh(rows: List[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    cfg = parse_config_llm(CONFIG)
    api_key = os.environ.get("OPENAI_API_KEY") or cfg.get("api_key")
    base_url = os.environ.get("OPENAI_BASE_URL") or cfg.get("base_url")
    model = args.normalize_model
    if not api_key or not base_url:
        raise RuntimeError("Missing API config. Set OPENAI_API_KEY/OPENAI_BASE_URL or evaluation/judge.example.yaml llm fields.")

    out_path = OUT_DIR / "normalized_zh.jsonl"
    done = {x["id"]: x for x in read_jsonl(out_path)}
    results = list(done.values())
    pending = [row for row in rows if row["id"] not in done]
    if not pending:
        return dedupe_by_id(results)

    def run_one(row: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(row)
        out.update(call_openai_normalize(row, model, api_key, base_url, args.timeout, args.retries))
        return out

    with out_path.open("a", encoding="utf-8") as f:
        print(f"[normalize] running {len(pending)} pending samples with {args.workers} workers", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futures = {ex.submit(run_one, row): row for row in pending}
            for i, fut in enumerate(as_completed(futures), start=1):
                row = futures[fut]
                try:
                    item = fut.result()
                except Exception as err:
                    print(f"[normalize:error] {i}/{len(pending)} {row['method']} {row['id']} {err}", flush=True)
                    continue
                print(f"[normalize:done] {i}/{len(pending)} {item['method']} {item['id']}", flush=True)
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
                results.append(item)
    return dedupe_by_id(results)


def parse_config_llm(path: Path) -> Dict[str, str]:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    out: Dict[str, str] = {}
    in_llm = False
    for line in text.splitlines():
        if re.match(r"^\s*llm\s*:\s*$", line):
            in_llm = True
            continue
        if in_llm and re.match(r"^\S", line):
            break
        if in_llm:
            m = re.match(r'^\s*(model|api_key|base_url)\s*:\s*["\']?([^"\']+)["\']?\s*$', line)
            if m:
                out[m.group(1)] = m.group(2).strip()
    return out


JUDGE_SYSTEM = """You are an expert evaluator for CBT counseling dialogues.
Your task is to judge whether the therapist response appropriately handles a mismatch between the client's verbal content and nonverbal cue.
Return only a valid JSON object."""


def build_judge_prompt(row: Dict[str, Any]) -> str:
    return f"""Evaluate the therapist response using the following criteria.

Definitions:
- IAR (Incongruence Awareness Rate): 1 if the response recognizes a potential mismatch or tension between verbal content and nonverbal cue; otherwise 0.
- CCR (Cautious Clarification Rate): 1 if the response uses cautious, tentative, or open-ended clarification rather than making assertive interpretations; otherwise 0.
- NCU (Nonverbal Cue Utilization): score from 1 to 5 measuring how effectively the response uses the nonverbal cue.
- CBT Utility: score from 1 to 5 measuring whether the response uses the cue to support CBT-relevant work such as emotion clarification, automatic-thought exploration, cognition-behavior links, guided discovery, or intervention planning.

Important:
- Do not reward a response merely for being empathic. It must use or address the nonverbal cue/incongruence.
- Penalize overconfident mind-reading or unsupported interpretations.
- If the response is generic and ignores the cue, IAR=0 and NCU should be low.

Case:
Previous therapist turn:
{row.get('previous_therapist', '')}

Client verbal content:
{row.get('client_text', '')}

Nonverbal cue / incongruence:
{row.get('visual_cue', '')}

Therapist response to evaluate:
{row.get('therapist_response', '')}

Return JSON with exactly these keys:
{{
  "iar": 0 or 1,
  "ccr": 0 or 1,
  "ncu": integer from 1 to 5,
  "cbt_utility": integer from 1 to 5,
  "overinterpretation": 0 or 1,
  "rationale": "brief reason"
}}"""


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"No JSON object found: {text[:200]}")
    return json.loads(m.group(0))


def call_openai_judge(row: Dict[str, Any], model: str, api_key: str, base_url: str, timeout: int, retries: int) -> Dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": build_judge_prompt(row)},
                ],
                temperature=0,
                max_tokens=512,
            )
            content = resp.choices[0].message.content or ""
            parsed = extract_json_object(content)
            return {
                "iar": int(parsed["iar"]),
                "ccr": int(parsed["ccr"]),
                "ncu": int(parsed["ncu"]),
                "cbt_utility": int(parsed["cbt_utility"]),
                "overinterpretation": int(parsed.get("overinterpretation", 0)),
                "rationale": str(parsed.get("rationale", "")),
            }
        except Exception as err:  # pragma: no cover - network/API dependent
            last_err = err
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"Judge failed for {row.get('id')}: {last_err}")


def judge_samples(samples: List[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    cfg = parse_config_llm(CONFIG)
    api_key = os.environ.get("OPENAI_API_KEY") or cfg.get("api_key")
    base_url = os.environ.get("OPENAI_BASE_URL") or cfg.get("base_url")
    model = args.judge_model
    if not api_key or not base_url:
        raise RuntimeError("Missing API config. Set OPENAI_API_KEY/OPENAI_BASE_URL or evaluation/judge.example.yaml llm fields.")

    out_path = OUT_DIR / "judgments.jsonl"
    done = {x["id"]: x for x in read_jsonl(out_path)}
    results = list(done.values())

    pending = [row for row in samples if row["id"] not in done]
    if not pending:
        return results

    def run_one(row: Dict[str, Any]) -> Dict[str, Any]:
        judged = dict(row)
        judged.update(call_openai_judge(row, model, api_key, base_url, args.timeout, args.retries))
        return judged

    with out_path.open("a", encoding="utf-8") as f:
        if args.workers <= 1:
            for idx, row in enumerate(pending, start=1):
                print(f"[judge] {idx}/{len(pending)} {row['method']} {row['id']}", flush=True)
                judged = run_one(row)
                f.write(json.dumps(judged, ensure_ascii=False) + "\n")
                f.flush()
                results.append(judged)
        else:
            print(f"[judge] running {len(pending)} pending samples with {args.workers} workers", flush=True)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futures = {ex.submit(run_one, row): row for row in pending}
                done_count = 0
                for fut in as_completed(futures):
                    row = futures[fut]
                    done_count += 1
                    try:
                        judged = fut.result()
                    except Exception as err:
                        print(f"[judge:error] {done_count}/{len(pending)} {row['method']} {row['id']} {err}", flush=True)
                        continue
                    print(f"[judge:done] {done_count}/{len(pending)} {judged['method']} {judged['id']}", flush=True)
                    f.write(json.dumps(judged, ensure_ascii=False) + "\n")
                    f.flush()
                    results.append(judged)
    return results


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = [
        "iar",
        "ccr",
        "ncu",
        "cbt_utility",
        "overinterpretation",
        "crss",
        "ncrss",
        "explicit_nonverbal_keyword",
        "cautious_keyword",
        "cbt_keyword",
    ]
    summary: Dict[str, Any] = {}
    for method in ("our", "mirror", "m2cosc"):
        group = [x for x in rows if x.get("method") == method]
        item: Dict[str, Any] = {"n": len(group)}
        for metric in metrics:
            vals = [float(x[metric]) for x in group if metric in x and x[metric] is not None and not math.isnan(float(x[metric]))]
            item[metric] = sum(vals) / len(vals) if vals else None
        summary[method] = item
    return summary


def write_table(summary: Dict[str, Any], path: Path) -> None:
    def fmt(x: Any) -> str:
        return "--" if x is None else f"{x:.3f}"

    rows = []
    label = {"our": "DMT-CBT", "mirror": "Mirror", "m2cosc": "M2CoSC"}
    for method in ("mirror", "m2cosc", "our"):
        s = summary.get(method, {})
        rows.append(
            f"{label[method]} & {fmt(s.get('iar'))} & {fmt(s.get('ccr'))} & "
            f"{fmt(s.get('ncu'))} & {fmt(s.get('cbt_utility'))} & "
            f"{fmt(s.get('ncrss', s.get('crss')))} \\\\"
        )
    table = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabular}{lccccc}
\toprule
\textbf{Method} & \textbf{IAR} & \textbf{CCR} & \textbf{NCU} & \textbf{CBT Utility} & \textbf{nCRSS} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Evaluation of therapist responses to language--nonverbal incongruence. IAR and CCR are rates judged by the configured judge; NCU and CBT Utility are rated on a 1--5 scale; nCRSS is computed with BGE-large-zh-v1.5 after normalizing both nonverbal cue descriptions and therapist responses into Chinese.}
\label{tab:nonverbal_incongruence}
\end{table}
"""
    path.write_text(table, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-method", type=int, default=30)
    parser.add_argument("--min-confidence", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--embedding-model-path", type=Path, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--judge-model", default=os.getenv("OPENAI_MODEL", ""))
    parser.add_argument("--normalize-model", default=os.getenv("OPENAI_MODEL", ""))
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--embed-only", action="store_true")
    parser.add_argument("--judge-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--normalize-zh-only", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_path = OUT_DIR / "samples.jsonl"
    embedded_path = OUT_DIR / "samples_with_crss.jsonl"
    judgment_path = OUT_DIR / "judgments.jsonl"
    normalized_path = OUT_DIR / "normalized_zh_with_ncrss.jsonl"

    if args.summarize_only:
        rows = dedupe_by_id(read_jsonl(judgment_path))
        if not rows:
            rows = dedupe_by_id(read_jsonl(embedded_path))
        summary = summarize(rows)
        write_jsonl(OUT_DIR / "judgments_dedup.jsonl", rows)
        write_json(OUT_DIR / "summary.json", summary)
        write_table(summary, OUT_DIR / "table.tex")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.normalize_zh_only:
        rows = dedupe_by_id(read_jsonl(OUT_DIR / "judgments_dedup.jsonl"))
        if not rows:
            rows = dedupe_by_id(read_jsonl(embedded_path if embedded_path.exists() else sample_path))
        normalized = normalize_samples_to_zh(rows, args)
        normalized = compute_crss(normalized, args.embedding_model_path, args.batch_size)
        write_jsonl(normalized_path, normalized)
        summary = summarize(normalized)
        write_json(OUT_DIR / "summary_normalized.json", summary)
        write_table(summary, OUT_DIR / "table_normalized.tex")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if not args.judge_only:
        samples = build_samples(args.seed, args.per_method, args.min_confidence)
        write_jsonl(sample_path, samples)
        write_json(OUT_DIR / "sampling_meta.json", {
            "seed": args.seed,
            "per_method": args.per_method,
            "min_confidence_for_baselines": args.min_confidence,
            "sample_path": str(sample_path),
        })
        print(f"[build] wrote {len(samples)} samples to {sample_path}")
    else:
        samples = read_jsonl(embedded_path if embedded_path.exists() else sample_path)

    if args.build_only:
        return

    if not args.judge_only:
        embedded = compute_crss(samples, args.embedding_model_path, args.batch_size)
        write_jsonl(embedded_path, embedded)
        print(f"[embed] wrote {len(embedded)} rows to {embedded_path}")
    else:
        embedded = samples

    if args.embed_only:
        summary = summarize(embedded)
        write_json(OUT_DIR / "summary_auto_only.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    judged = judge_samples(embedded, args)
    summary = summarize(judged)
    write_json(OUT_DIR / "summary.json", summary)
    write_table(summary, OUT_DIR / "table.tex")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
