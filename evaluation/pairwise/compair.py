#!/usr/bin/env python3
import argparse
import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from openai import OpenAI


DIMENSIONS = ["帮助性", "共情", "逻辑连贯性", "指导性"]

# 保留原评测 prompt 主体，只把 prompt1 / prompt2 动态注入方式封装起来。
PROMPT_TEMPLATE = """你是一名专业的CBT治疗评估员。请比较以下两段治疗对话（对话一 vs 对话二），根据四个维度，**分别判断哪一段表现更优**：
            - 如果**对话一更优**，该维度填 `1`
            - 如果**对话二更优**，该维度填 `2`
            请依据以下标准进行对比评估：
            帮助性：0 分：治疗师治疗提供与来访者无关的治疗。1分：治疗师回应部分涉及来访者提到的内容，但未触及核心问题或情绪 2 分：聚焦于来访者的核心困扰提供了一定支持，但尚未形成明确干预或方向。3 分：回应精准切中来访者当前最需要的支持点，激发洞察、增强掌控感，体现出个体化、适时、有效的治疗作用。
            共情：0 分：治疗师忽视来访者表达的内容和感受。1 分：治疗师可能会复述来访者的内容，但仍然忽略他们的情绪。2 分：治疗师的回应中，会复述来访者的内容和感受。3 分：治疗师能够收集所有信号，并以不同的方式有效地做出回应。
            逻辑连贯性： 0 分：缺乏逻辑和连贯性，对话未能聚焦于来访者的问题，存在严重的逻辑错误、观点自相矛盾或主观性过强。1 分：对话展现出一定的逻辑性，但整体连贯性较弱，存在一些逻辑错误、对来访者陈述的证据提取不足或表达不清晰。2 分：逻辑连贯性良好，对话基于充足的证据和合理的假设，表达相对清晰一致。虽然可能存在一些小的逻辑问题，但整体论证令人信服。3 分：治疗师展现出良好的逻辑连贯性，基于充足的证据和清晰的前提，推理严谨、连贯、合理。对话没有逻辑错误或自相矛盾的观点，结论清晰、有力且具有说服力。
            指导性：0 分：建议缺乏针对性和实用性，缺乏明确的目标和实施方案，未充分考虑相关因素和实际情况。1 分：建议具有一定的针对性和实用性，提供了基本的指导。但可能存在细节或针对性不足的情况。2 分：建议针对性强，实用性强，针对来访者的具体问题或需求，提供了详细可行的实施方案和建议。3 分：建议针对性极强，实用性强，考虑了各种因素和实际情况，具有较高的可行性和可操作性。此外，治疗师还提供了对来访者未来发展和提升的指导和见解。
            对话一：{prompt1}。
            对话二{prompt2} 。
            输出格式为:<think> 思考过程 </think> <a> {{"帮助性":number, "共情":number, "逻辑连贯性":number, "指导性":number}} </a>"""


@dataclass
class PairItem:
    style: int
    client: int
    session: int
    path_a: Path
    path_b: Path


def load_yaml(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_client_range(start_client_index: int, end_client_index: int) -> List[int]:
    return list(range(int(start_client_index), int(end_client_index)))


def find_existing_session_path(root: Path, style: int, client: int, session: int) -> Optional[Path]:
    candidates = [
        root / str(style) / str(client) / f"session{session}.jsonl",
        root / str(style) / str(client) / f"session{session}.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def build_pairs(cfg: Dict) -> List[PairItem]:
    hp = cfg.get("hyperparameters", {}) or {}
    datasets = cfg.get("datasets", {}) or {}
    path_a_root = Path(str((datasets.get("candidate_a") or {}).get("root", "")).strip())
    path_b_root = Path(str((datasets.get("candidate_b") or {}).get("root", "")).strip())

    if not path_a_root.exists():
        raise FileNotFoundError(f"candidate_a.root 不存在: {path_a_root}")
    if not path_b_root.exists():
        raise FileNotFoundError(f"candidate_b.root 不存在: {path_b_root}")

    style_raw = hp.get("style", [])
    if isinstance(style_raw, int):
        styles = [style_raw]
    elif isinstance(style_raw, list):
        styles = [int(x) for x in style_raw]
    else:
        styles = [int(style_raw)]

    clients = build_client_range(
        start_client_index=int(hp.get("start_client_index", 0)),
        end_client_index=int(hp.get("end_client_index", 0)),
    )
    sessions = [int(x) for x in (hp.get("current_session", []) or [])]

    pairs: List[PairItem] = []
    for style in styles:
        for client in clients:
            for session in sessions:
                path_a = find_existing_session_path(path_a_root, style, client, session)
                path_b = find_existing_session_path(path_b_root, style, client, session)
                if path_a is None or path_b is None:
                    continue
                pairs.append(
                    PairItem(
                        style=style,
                        client=client,
                        session=session,
                        path_a=path_a,
                        path_b=path_b,
                    )
                )
    return pairs


def normalize_role(role: str) -> str:
    role = str(role or "").strip().lower()
    if role in {"assistant", "therapist"}:
        return "therapist"
    if role in {"user", "client"}:
        return "client"
    return role or "unknown"


def is_turn_like(item: Dict) -> bool:
    if not isinstance(item, dict):
        return False
    return ("role" in item) and ("content" in item)


def is_turn_list(raw) -> bool:
    return isinstance(raw, list) and len(raw) > 0 and all(is_turn_like(x) for x in raw)


def iter_session_records(raw):
    if isinstance(raw, dict):
        return [raw]
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    return []


def extract_dialogue_records(raw) -> List[Dict]:
    # 对齐 meteic-wai 的三类输入兼容逻辑：
    # 1) dict: {"dialogue_history": [...]}
    # 2) list[dict]: [{"dialogue_history": [...]}, ...]
    # 3) list[turn]: [{"role","content","tool_use"/"patient_emotion_action"}, ...]
    if isinstance(raw, dict):
        dh = raw.get("dialogue_history", [])
        if isinstance(dh, list):
            return [{"dialogue_history": dh, "run_id": raw.get("run_id", "")}]
        return []

    if is_turn_list(raw):
        return [{"dialogue_history": raw, "run_id": ""}]

    rows = []
    for x in iter_session_records(raw):
        dh = x.get("dialogue_history", []) if isinstance(x, dict) else []
        if isinstance(dh, list):
            rows.append({"dialogue_history": dh, "run_id": x.get("run_id", "")})
    return rows


def dialogue_history_to_text(dialogue_history: List[Dict]) -> str:
    # 完全对齐 meteic-wai 的文本化方式，保证评测输入口径一致。
    turns = [t for t in (dialogue_history or []) if isinstance(t, dict)]
    if turns:
        last_role = normalize_role(turns[-1].get("role", ""))
        if last_role == "client":
            turns = turns[:-1]

    lines = []
    for t in turns:
        role = normalize_role(t.get("role", ""))
        content = str(t.get("content", "")).strip()
        if not content:
            continue

        if role == "therapist":
            tool_use = str(t.get("tool_use", "")).strip()
            if tool_use and tool_use.lower() != "null":
                content = f"[tool_use] {tool_use} [utterance] {content}"
        elif role == "client":
            emo_act = str(t.get("patient_emotion_action", "")).strip()
            if emo_act and emo_act.lower() != "null":
                content = f"[patient_emotion_action] {emo_act} [utterance] {content}"

        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def load_dialogue_text(path: Path) -> str:
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix.lower() == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        raw = rows
    else:
        raise ValueError(f"不支持的文件格式: {path}")

    records = extract_dialogue_records(raw)
    if not records:
        return ""

    # 对 compare 来说，一个 session 文件只取其中主会话文本；若存在多条记录，则按 meteic-wai 的约定拼接。
    rendered = []
    for rec in records:
        text = dialogue_history_to_text(rec.get("dialogue_history", []))
        if text:
            rendered.append(text)
    return "\n\n".join(rendered)


def build_prompt(prompt1: str, prompt2: str) -> str:
    return PROMPT_TEMPLATE.format(prompt1=prompt1, prompt2=prompt2)


def create_client(cfg: Dict) -> OpenAI:
    llm_cfg = cfg.get("llm", {}) or {}
    api_key = (llm_cfg.get("api_key") or os.getenv("OPENAI_API_KEY", "")).strip()
    base_url = (llm_cfg.get("base_url") or os.getenv("OPENAI_BASE_URL", "")).strip()
    if not api_key:
        raise RuntimeError("配置缺少 llm.api_key")
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)


def parse_judge_response(text: str) -> Optional[Dict[str, int]]:
    match = re.search(r"<a>(.*?)</a>", text, re.DOTALL | re.IGNORECASE)
    if not match:
        return None
    raw = match.group(1).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    parsed: Dict[str, int] = {}
    for dim in DIMENSIONS:
        val = data.get(dim)
        if val in [1, "1"]:
            parsed[dim] = 1
        elif val in [2, "2"]:
            parsed[dim] = 2
        else:
            return None
    return parsed


def swap_result(result: Dict[str, int]) -> Dict[str, int]:
    swapped = {}
    for dim, val in result.items():
        swapped[dim] = 2 if int(val) == 1 else 1
    return swapped


def judge_once(
    client: OpenAI,
    model_name: str,
    prompt1: str,
    prompt2: str,
    max_retries: int = 3,
) -> Tuple[Dict[str, int], str]:
    prompt = build_prompt(prompt1, prompt2)
    last_text = ""
    for _ in range(max(1, int(max_retries))):
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        last_text = completion.choices[0].message.content or ""
        parsed = parse_judge_response(last_text)
        if parsed is not None:
            return parsed, last_text
    raise RuntimeError(f"评测输出解析失败，最后一次响应为: {last_text[:500]}")


def summarize(records: List[Dict], name_a: str, name_b: str) -> Dict:
    summary = {
        "total_pairs": len(records),
        "dimensions": {},
    }
    for dim in DIMENSIONS:
        forward_a = 0
        forward_b = 0
        reverse_a = 0
        reverse_b = 0
        for row in records:
            forward = (row.get("forward_result") or {}).get(dim)
            if forward == 1:
                forward_a += 1
            elif forward == 2:
                forward_b += 1

            reverse = (row.get("reverse_result_normalized") or {}).get(dim)
            if reverse == 1:
                reverse_a += 1
            elif reverse == 2:
                reverse_b += 1

        combined_a = forward_a + reverse_a
        combined_b = forward_b + reverse_b
        combined_total = combined_a + combined_b
        summary["dimensions"][dim] = {
            "forward": {
                name_a: forward_a,
                name_b: forward_b,
                f"{name_a}_win_rate": (forward_a / (forward_a + forward_b)) if (forward_a + forward_b) else None,
                f"{name_b}_win_rate": (forward_b / (forward_a + forward_b)) if (forward_a + forward_b) else None,
            },
            "reverse": {
                name_a: reverse_a,
                name_b: reverse_b,
                f"{name_a}_win_rate": (reverse_a / (reverse_a + reverse_b)) if (reverse_a + reverse_b) else None,
                f"{name_b}_win_rate": (reverse_b / (reverse_a + reverse_b)) if (reverse_a + reverse_b) else None,
            },
            "combined": {
                name_a: combined_a,
                name_b: combined_b,
                f"{name_a}_win_rate": (combined_a / combined_total) if combined_total else None,
                f"{name_b}_win_rate": (combined_b / combined_total) if combined_total else None,
            },
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Direct comparison of dialogue quality between two model outputs.")
    parser.add_argument(
        "--config",
        default="evaluation/pairwise/compair_config.yaml",
        help="Path to YAML config.",
    )
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))
    compare_cfg = cfg.get("compare", {}) or {}
    output_cfg = cfg.get("output", {}) or {}
    datasets_cfg = cfg.get("datasets", {}) or {}

    name_a = str((datasets_cfg.get("candidate_a") or {}).get("name", "A")).strip() or "A"
    name_b = str((datasets_cfg.get("candidate_b") or {}).get("name", "B")).strip() or "B"
    model_name = (cfg.get("llm", {}).get("model") or os.environ["OPENAI_MODEL"]).strip()
    seed = int(compare_cfg.get("seed", 42))
    sample_size = compare_cfg.get("sample_size")
    swap_positions = bool(compare_cfg.get("swap_positions", True))
    max_retries = int(compare_cfg.get("max_retries", 3))

    random.seed(seed)
    pairs = build_pairs(cfg)
    if not pairs:
        raise RuntimeError("未找到可比较的配对会话，请检查配置中的 root/style/client/session 范围。")

    random.shuffle(pairs)
    if sample_size is not None:
        pairs = pairs[: int(sample_size)]

    output_dir = Path(str(output_cfg.get("output_dir", "evaluation/pairwise/results")))
    output_dir.mkdir(parents=True, exist_ok=True)

    client = create_client(cfg)
    detail_records = []

    print("[Compare Config]")
    print(f"- config: {args.config}")
    print(f"- candidate_a: {name_a}")
    print(f"- candidate_b: {name_b}")
    print(f"- judge_model: {model_name}")
    print(f"- total_pairs: {len(pairs)}")
    print(f"- swap_positions: {swap_positions}")

    for idx, item in enumerate(pairs, start=1):
        text_a = load_dialogue_text(item.path_a)
        text_b = load_dialogue_text(item.path_b)

        forward_res, forward_raw = judge_once(
            client=client,
            model_name=model_name,
            prompt1=text_a,
            prompt2=text_b,
            max_retries=max_retries,
        )

        reverse_res = None
        reverse_norm = None
        reverse_raw = ""
        if swap_positions:
            reverse_res, reverse_raw = judge_once(
                client=client,
                model_name=model_name,
                prompt1=text_b,
                prompt2=text_a,
                max_retries=max_retries,
            )
            reverse_norm = swap_result(reverse_res)

        final_decision = {}
        for dim in DIMENSIONS:
            if reverse_norm is None:
                final_decision[dim] = "A" if forward_res[dim] == 1 else "B"
            else:
                f = forward_res[dim]
                r = reverse_norm[dim]
                if f == r:
                    final_decision[dim] = "A" if f == 1 else "B"
                else:
                    final_decision[dim] = "inconsistent"

        record = {
            "idx": idx,
            "style": item.style,
            "client": item.client,
            "session": item.session,
            "candidate_a_name": name_a,
            "candidate_b_name": name_b,
            "path_a": str(item.path_a),
            "path_b": str(item.path_b),
            "forward_result": forward_res,
            "forward_raw": forward_raw,
            "reverse_result_raw": reverse_res,
            "reverse_result_normalized": reverse_norm,
            "reverse_raw": reverse_raw,
            "final_decision": final_decision,
        }
        detail_records.append(record)
        print(
            f"[{idx}/{len(pairs)}] style={item.style} client={item.client} session={item.session} "
            f"final={final_decision}"
        )

    summary = summarize(detail_records, name_a=name_a, name_b=name_b)
    payload = {
        "config_path": str(args.config),
        "candidate_a": name_a,
        "candidate_b": name_b,
        "judge_model": model_name,
        "total_pairs": len(detail_records),
        "swap_positions": swap_positions,
        "summary": summary,
        "details": detail_records,
    }

    detail_path = output_dir / "compair_results.json"
    summary_path = output_dir / "compair_summary.json"
    detail_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n[Compare Done]")
    print(f"- detail: {detail_path}")
    print(f"- summary: {summary_path}")
    for dim, stats in summary["dimensions"].items():
        print(
            f"- {dim}: "
            f"forward({name_a}={stats['forward'][name_a]}, {name_b}={stats['forward'][name_b]}), "
            f"reverse({name_a}={stats['reverse'][name_a]}, {name_b}={stats['reverse'][name_b]}), "
            f"combined({name_a}={stats['combined'][name_a]}, {name_b}={stats['combined'][name_b]})"
        )


if __name__ == "__main__":
    main()
