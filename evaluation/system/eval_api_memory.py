#!/usr/bin/env python3
import argparse
import json
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

from eval_common import (
    excluded_sessions,
    embedding_cosine,
    load_json,
    load_jsonl,
    load_yaml_like_json,
    make_output_dir,
    normalize_text,
    resolve_similarity_model_path,
    similarity_backend_name,
    write_result,
)


DEFAULT_SPEC = "evaluation/system/eval_spec.yaml"


def load_prompt_config(path: Path):
    data = load_yaml_like_json(path) or {}
    if not isinstance(data, dict):
        raise RuntimeError(f"prompt config 不是 dict: {path}")
    llm = data.get("llm") or {}
    if not isinstance(llm, dict):
        raise RuntimeError(f"prompt config 缺少 llm 配置: {path}")
    model = str((llm.get("model") or os.getenv("OPENAI_MODEL", ""))).strip()
    api_key = str((llm.get("api_key") or os.getenv("OPENAI_API_KEY", ""))).strip()
    base_url = str((llm.get("base_url") or os.getenv("OPENAI_BASE_URL", ""))).strip().rstrip("/")
    if not model or not api_key or not base_url:
        raise RuntimeError(f"prompt config llm 配置不完整: {path}")
    return {
        "model": model,
        "api_key": api_key,
        "base_url": base_url,
        "ssl_verify": True,
    }


def iter_clients(start, end):
    return range(int(start), int(end))


def resolve_ranges(spec):
    hp = spec.get("hyperparameters", {}) or {}
    styles = hp.get("style", []) or []
    if isinstance(styles, int):
        styles = [styles]
    start_client = int(hp.get("start_client_index", 0))
    end_client = int(hp.get("end_client_index", 0))
    sessions = hp.get("current_session", []) or []
    return styles, start_client, end_client, sessions


def _client_path_variants(root: Path, style: int, client: int, session_num: int, suffix: str):
    return [
        root / str(style) / str(client) / f"session{session_num}.{suffix}",
    ]


def find_existing_path(root: Path, style: int, client: int, session_num: int, suffix: str):
    for path in _client_path_variants(root, style, client, session_num, suffix):
        if path.exists():
            return path
    return None


def load_gold_state(train_base_root: Path, style: int, client: int, session_num: int):
    gold_path = find_existing_path(train_base_root, style, client, session_num, "jsonl")
    if gold_path is None:
        raise FileNotFoundError(
            f"未找到 gold turn file: root={train_base_root} style={style} client={client} session={session_num}"
        )
    rows = load_jsonl(gold_path)
    if not rows:
        return {}, gold_path
    return rows[-1].get("state_after", {}) or {}, gold_path


def load_system_state(datasets_root: Path, style: int, client: int, session_num: int):
    record = find_existing_path(datasets_root, style, client, session_num, "jsonl")
    if record:
        rows = load_jsonl(record)
        return (rows[-1].get("state", {}) if rows else {}), record
    data_path = find_existing_path(datasets_root, style, client, session_num, "json")
    if data_path is None:
        return {}, None
    data = load_json(data_path)
    return data.get("final_state_ccd", {}) or {}, data_path


def load_compair_dialogue(datasets_compair_root: Path, style: int, client: int, session_num: int):
    data_path = find_existing_path(datasets_compair_root, style, client, session_num, "json")
    if data_path is None:
        raise FileNotFoundError(
            f"未找到 datasets_compair session file: root={datasets_compair_root} style={style} client={client} session={session_num}"
        )
    data = load_json(data_path)
    if not isinstance(data, list):
        raise RuntimeError(f"datasets_compair session 不是 list: {data_path}")
    return data, data_path


def render_dialogue_text(messages):
    rendered = []
    for idx, item in enumerate(messages, start=1):
        if not isinstance(item, dict):
            continue
        role = item.get("role", "")
        content = normalize_text(item.get("content", ""))
        if role == "assistant":
            tool_use = normalize_text(item.get("tool_use", "null")) or "null"
            rendered.append(
                f"[Turn {idx}] therapist\n"
                f"tool_use: {tool_use}\n"
                f"content: {content}"
            )
        elif role == "user":
            action = normalize_text(item.get("patient_emotion_action", ""))
            if action:
                rendered.append(
                    f"[Turn {idx}] client\n"
                    f"patient_emotion_action: {action}\n"
                    f"content: {content}"
                )
            else:
                rendered.append(
                    f"[Turn {idx}] client\n"
                    f"content: {content}"
                )
    return "\n\n".join(rendered).strip()


def build_api_prompt(dialogue_text: str, target_keys):
    key_list = "\n".join(f"- {key}" for key in target_keys) if target_keys else "- 无固定字段"
    return (
        "你是 CBT 多轮会谈状态抽取器。\n"
        "请根据下面完整的心理咨询会谈记录，抽取该 session 结束时的 final_state_ccd。\n"
        "要求：\n"
        "1. 只保留会谈中有充分依据的信息，不要臆测。\n"
        "2. 输出必须是 JSON object，不要额外解释。\n"
        "3. 优先使用下面列出的字段；没有依据的字段不要输出。\n"
        "4. 字段值尽量简洁、信息完整，贴近咨询状态总结。\n\n"
        "建议字段如下：\n"
        f"{key_list}\n\n"
        "会谈记录：\n"
        f"{dialogue_text}\n"
    )


def call_openai_compatible(llm_cfg, prompt, timeout_sec=180, max_retries=3):
    url = f"{llm_cfg['base_url']}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {llm_cfg['api_key']}",
    }
    payload = {
        "model": llm_cfg["model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
    }
    verify_ssl = bool(llm_cfg.get("ssl_verify", True))
    ssl_context = ssl.create_default_context() if verify_ssl else ssl._create_unverified_context()
    raw_text = ""
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec, context=ssl_context) as resp:
                body = resp.read().decode("utf-8")
            data = json.loads(body)
            raw_text = (
                (((data.get("choices") or [{}])[0].get("message") or {}).get("content"))
                or ""
            ).strip()
            if raw_text:
                return raw_text, attempt
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            raw_text = err_body or str(exc)
        except Exception as exc:
            raw_text = str(exc)
        if attempt < max_retries:
            time.sleep(min(2 * attempt, 5))
    raise RuntimeError(f"API 调用失败: {raw_text}")


def parse_json_object(text: str):
    if not isinstance(text, str):
        return {}
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            obj = json.loads(snippet)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def metric_state_similarity(rows, similarity_model_path, compare_system=False):
    api_scores = []
    system_scores = []
    detail_rows = []
    for row in rows:
        gold_state = row.get("gold_state", {}) or {}
        api_state = row.get("api_state", {}) or {}
        system_state = row.get("system_state", {}) or {}
        api_sim = embedding_cosine(gold_state, api_state, similarity_model_path)
        api_scores.append(api_sim)
        detail = {
            "style": row["style"],
            "client": row["client"],
            "session_num": row["session_num"],
            "api_embedding_cosine_similarity": api_sim,
            "gold_keys": sorted((gold_state or {}).keys()),
            "api_keys": sorted((api_state or {}).keys()),
        }
        if compare_system:
            system_sim = embedding_cosine(gold_state, system_state, similarity_model_path)
            system_scores.append(system_sim)
            detail["system_embedding_cosine_similarity"] = system_sim
            detail["api_minus_system"] = api_sim - system_sim
            detail["system_keys"] = sorted((system_state or {}).keys())
        detail_rows.append(detail)
    def _mean(vals):
        return (sum(vals) / len(vals)) if vals else None
    payload = {
        "api_memory_extraction": {
            "embedding_cosine_similarity": _mean(api_scores),
            "evaluated_sessions": len(api_scores),
        },
        "rows": detail_rows,
    }
    if compare_system:
        payload["system_final_state"] = {
            "embedding_cosine_similarity": _mean(system_scores),
            "evaluated_sessions": len(system_scores),
        }
        payload["api_minus_system_mean"] = (
            _mean([x["api_minus_system"] for x in detail_rows]) if detail_rows else None
        )
    return payload


def main():
    parser = argparse.ArgumentParser(description="Evaluate API post-hoc memory extraction for final_state_ccd.")
    parser.add_argument("--spec", default=DEFAULT_SPEC)
    parser.add_argument("--output", default=None)
    parser.add_argument("--style", type=int, nargs="*")
    parser.add_argument("--client-start", type=int, default=None)
    parser.add_argument("--client-end", type=int, default=None)
    parser.add_argument("--sessions", type=int, nargs="*")
    parser.add_argument("--compare-system", action="store_true")
    args = parser.parse_args()

    spec = load_yaml_like_json(Path(args.spec))
    styles, client_start, client_end, sessions = resolve_ranges(spec)
    if args.style:
        styles = list(args.style)
    if args.client_start is not None:
        client_start = int(args.client_start)
    if args.client_end is not None:
        client_end = int(args.client_end)
    if args.sessions:
        sessions = list(args.sessions)

    api_cfg = spec.get("api_memory_eval", {}) or {}
    prompt_cfg_path = Path(str(api_cfg.get("prompt_config_path", "evaluation/judge.example.yaml")))
    datasets_compair_root = Path(str(api_cfg.get("datasets_compair_root", "data/DMTCorpus/eval/dialogues")))
    datasets_root = Path(str(api_cfg.get("datasets_root", "data/DMTCorpus/eval/dialogues")))
    train_base_root = Path(str((spec.get("hyperparameters", {}) or {}).get("source_root", "data/DMTCorpus/eval/trajectories")))
    timeout_sec = int(api_cfg.get("request_timeout_sec", 180))
    max_retries = int(api_cfg.get("max_retries", 3))
    ssl_verify = bool(api_cfg.get("ssl_verify", True))
    output_path = Path(args.output or str(api_cfg.get("output_path", "runs/system/api_memory_eval_summary.json")))
    llm_cfg = load_prompt_config(prompt_cfg_path)
    llm_cfg["ssl_verify"] = ssl_verify
    similarity_model_path = resolve_similarity_model_path(spec)

    excluded = excluded_sessions(train_base_root)
    extracted_rows = []
    raw_generations = []

    for style in styles:
        for client in iter_clients(client_start, client_end):
            for session_num in sessions:
                if (style, client, session_num) in excluded:
                    continue
                dialogue, compair_path = load_compair_dialogue(datasets_compair_root, style, client, session_num)
                gold_state, gold_path = load_gold_state(train_base_root, style, client, session_num)
                system_state = {}
                system_path = None
                if args.compare_system:
                    system_state, system_path = load_system_state(datasets_root, style, client, session_num)
                target_keys = sorted(set((gold_state or {}).keys()) | set((system_state or {}).keys()))
                dialogue_text = render_dialogue_text(dialogue)
                prompt = build_api_prompt(dialogue_text, target_keys)
                raw_text, attempts = call_openai_compatible(
                    llm_cfg=llm_cfg,
                    prompt=prompt,
                    timeout_sec=timeout_sec,
                    max_retries=max_retries,
                )
                api_state = parse_json_object(raw_text)
                extracted_rows.append(
                    {
                        "style": style,
                        "client": client,
                        "session_num": session_num,
                        "gold_state": gold_state,
                        "system_state": system_state,
                        "api_state": api_state,
                    }
                )
                raw_generations.append(
                    {
                        "style": style,
                        "client": client,
                        "session_num": session_num,
                        "datasets_compair_path": str(compair_path),
                        "gold_path": str(gold_path),
                        "system_path": str(system_path) if system_path else None,
                        "target_keys": target_keys,
                        "api_model": llm_cfg["model"],
                        "attempts": attempts,
                        "prompt": prompt,
                        "api_raw": raw_text,
                        "api_state": api_state,
                        "gold_state": gold_state,
                        "system_state": system_state,
                    }
                )

    metrics = metric_state_similarity(extracted_rows, similarity_model_path, compare_system=args.compare_system)
    payload = {
        "agent": "api_memory_extraction",
        "llm_model": llm_cfg["model"],
        "datasets_compair_root": str(datasets_compair_root),
        "datasets_root": str(datasets_root),
        "train_base_root": str(train_base_root),
        "styles": styles,
        "client_range": [client_start, client_end],
        "sessions": sessions,
        "compare_system": bool(args.compare_system),
        "ssl_verify": ssl_verify,
        "metrics": {
            "api_memory_extraction": metrics["api_memory_extraction"],
            "similarity_backend": similarity_backend_name(),
        },
        "rows": metrics["rows"],
    }
    if args.compare_system:
        payload["metrics"]["system_final_state"] = metrics["system_final_state"]
        payload["metrics"]["api_minus_system_mean"] = metrics["api_minus_system_mean"]

    write_result(output_path, payload)
    generations_path = output_path.with_name(output_path.stem.replace("_summary", "") + "_generations.jsonl")
    make_output_dir(generations_path)
    with generations_path.open("w", encoding="utf-8") as f:
        for row in raw_generations:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("[API Memory Eval] 完成")
    print(f"- output: {output_path}")
    print(f"- generations: {generations_path}")
    print(f"- api_model: {llm_cfg['model']}")
    print(f"- evaluated_sessions: {metrics['api_memory_extraction']['evaluated_sessions']}")
    print(f"- api_embedding_cosine_similarity: {metrics['api_memory_extraction']['embedding_cosine_similarity']}")
    if args.compare_system:
        print(f"- system_embedding_cosine_similarity: {metrics['system_final_state']['embedding_cosine_similarity']}")
        print(f"- api_minus_system_mean: {metrics['api_minus_system_mean']}")


if __name__ == "__main__":
    main()
