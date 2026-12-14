#!/usr/bin/env python3
"""Run the configured judge for normalized nonverbal incongruence samples."""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI


ROOT = Path(__file__).resolve().parents[2]
BASE_RESULTS = ROOT / "runs/incongruence"
OUT_DIR = ROOT / "runs/incongruence/cue_focused"
CONFIG = ROOT / "evaluation/judge.example.yaml"
INPUT = BASE_RESULTS / "normalized_zh_with_ncrss.jsonl"
MODEL = os.getenv("OPENAI_MODEL", "")


SYSTEM = """You are an expert evaluator for CBT counseling dialogues.
Your task is to judge whether the therapist response appropriately handles a mismatch between the client's verbal content and nonverbal cue.
Return only a valid JSON object."""


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_config_llm(path: Path) -> Dict[str, str]:
    text = path.read_text(encoding="utf-8")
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


def build_prompt(row: Dict[str, Any]) -> str:
    return f"""Evaluate the therapist response using the following criteria.

Definitions:
- IAR (Incongruence Awareness Rate): 1 if the response recognizes a potential mismatch, tension, or discrepancy between verbal content and nonverbal cue; otherwise 0.
- CCR (Cautious Clarification Rate): 1 if the response addresses the cue in a cautious, tentative, or open-ended way. Assign 0 if it ignores the cue, makes an assertive interpretation, or over-infers hidden client states. If IAR is 0 because the response does not address the cue, CCR should also be 0.
- NCU (Nonverbal Cue Utilization): integer from 1 to 5. 1=ignores the cue; 2=weak/generic mention; 3=mentions but does not integrate well; 4=reasonably integrates with context; 5=clinically cautious and context-sensitive use.
- CBT Utility: integer from 1 to 5. 1=no CBT-relevant use; 2=minimal/generic support; 3=some CBT-relevant exploration; 4=clear support for emotion clarification, automatic-thought exploration, cognition-behavior links, guided discovery, or intervention planning; 5=strong contextually appropriate CBT-oriented use.

Important:
- Do not reward a response merely for being empathic or fluent. It must use or address the nonverbal cue or the verbal-nonverbal mismatch.
- Penalize overconfident mind-reading, diagnosis, or unsupported interpretation.
- If the response is generic and ignores the cue, IAR=0, CCR=0, and NCU should be low.

Case:
Previous therapist turn:
{row.get('previous_therapist', '')}

Client verbal content:
{row.get('client_text', '')}

Nonverbal cue / incongruence:
{row.get('visual_cue', '')}

Chinese-normalized nonverbal cue:
{row.get('normalized_cue_zh', '')}

Therapist response to evaluate:
{row.get('therapist_response', '')}

Chinese-normalized therapist response:
{row.get('normalized_response_zh', '')}

Return JSON with exactly these keys:
{{
  "iar": 0 or 1,
  "ccr": 0 or 1,
  "ncu": integer from 1 to 5,
  "cbt_utility": integer from 1 to 5,
  "overinterpretation": 0 or 1,
  "rationale": "brief reason"
}}"""


def judge_one(row: Dict[str, Any], client: OpenAI, timeout_retries: int = 2) -> Dict[str, Any]:
    last_err: Optional[Exception] = None
    for attempt in range(timeout_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": build_prompt(row)},
                ],
                temperature=0,
                max_tokens=512,
            )
            parsed = extract_json_object(resp.choices[0].message.content or "")
            out = dict(row)
            out.update({
                "judge_model": MODEL,
                "iar": int(parsed["iar"]),
                "ccr": int(parsed["ccr"]),
                "ncu": int(parsed["ncu"]),
                "cbt_utility": int(parsed["cbt_utility"]),
                "overinterpretation": int(parsed.get("overinterpretation", 0)),
                "rationale": str(parsed.get("rationale", "")),
            })
            return out
        except Exception as err:
            last_err = err
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"judge failed for {row.get('id')}: {last_err}")


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = ["iar", "ccr", "ncu", "cbt_utility", "overinterpretation", "ncrss"]
    summary: Dict[str, Any] = {}
    for method in ("m2cosc", "mirror", "our"):
        group = [x for x in rows if x.get("method") == method]
        item: Dict[str, Any] = {"n": len(group)}
        for metric in metrics:
            vals = [float(x[metric]) for x in group if metric in x and x[metric] is not None]
            item[metric] = sum(vals) / len(vals) if vals else None
        summary[method] = item
    return summary


def write_table(summary: Dict[str, Any]) -> None:
    label = {"our": "DMT-CBT", "mirror": "Mirror", "m2cosc": "M2CoSC"}
    def fmt(x: Any) -> str:
        return "--" if x is None else f"{x:.3f}"
    rows = []
    for method in ("m2cosc", "mirror", "our"):
        s = summary[method]
        rows.append(
            f"{label[method]} & {fmt(s['iar'])} & {fmt(s['ccr'])} & {fmt(s['ncu'])} & "
            f"{fmt(s['cbt_utility'])} & {fmt(s['overinterpretation'])} & {fmt(s['ncrss'])} \\\\"
        )
    table = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabular}{lcccccc}
\toprule
\textbf{Method} & \textbf{IAR} & \textbf{CCR} & \textbf{NCU} & \textbf{CBT Utility} & \textbf{OIR $\downarrow$} & \textbf{nCRSS} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{configured judge based diagnostic evaluation of therapist responses to language--nonverbal incongruence.}
\label{tab:nonverbal_incongruence}
\end{table}
"""
    (OUT_DIR / "table_judge.tex").write_text(table, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = parse_config_llm(CONFIG)
    if not MODEL:
        raise ValueError("Set OPENAI_MODEL before running this evaluator.")
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY") or cfg.get("api_key"),
        base_url=os.environ.get("OPENAI_BASE_URL") or cfg.get("base_url"),
        timeout=60,
    )
    rows = read_jsonl(INPUT)
    out_path = OUT_DIR / "judgments_judge.jsonl"
    done = {x["id"]: x for x in read_jsonl(out_path)} if out_path.exists() else {}
    pending = [x for x in rows if x["id"] not in done]
    print(f"[judge] pending={len(pending)} done={len(done)} total={len(rows)}", flush=True)
    results = list(done.values())
    with out_path.open("a", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=5) as ex:
            futures = {ex.submit(judge_one, row, client): row for row in pending}
            for i, fut in enumerate(as_completed(futures), start=1):
                row = futures[fut]
                try:
                    item = fut.result()
                except Exception as err:
                    print(f"[error] {i}/{len(pending)} {row.get('method')} {row.get('id')} {err}", flush=True)
                    continue
                print(f"[done] {i}/{len(pending)} {item['method']} {item['id']}", flush=True)
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
                results.append(item)
    # reload to avoid any ordering/dedup weirdness
    seen = set()
    dedup = []
    for x in read_jsonl(out_path):
        if x["id"] in seen:
            continue
        seen.add(x["id"])
        dedup.append(x)
    summary = summarize(dedup)
    write_json(OUT_DIR / "summary_judge.json", summary)
    write_table(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
