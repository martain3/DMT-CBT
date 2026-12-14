#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import copy
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import List, Tuple

import yaml

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "config.yaml"
DEFAULT_BATCH_CONFIG = BASE_DIR / "batch.yaml"
INTERACTION_PY = BASE_DIR / "interaction.py"


def _load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _load_keys(keys_arg: str, keys_file: str, keys_list=None) -> List[str]:
    keys: List[str] = []
    if isinstance(keys_list, list):
        keys.extend([str(x).strip() for x in keys_list if str(x).strip()])
    if keys_arg:
        keys.extend([x.strip() for x in keys_arg.split(",") if x.strip()])

    if keys_file:
        fp = Path(keys_file)
        if not fp.exists():
            raise FileNotFoundError(f"keys_file 不存在: {fp}")
        text = fp.read_text(encoding="utf-8").strip()
        if not text:
            return list(dict.fromkeys(keys))

        loaded = None
        try:
            loaded = yaml.safe_load(text)
        except Exception:
            loaded = None

        if isinstance(loaded, list):
            keys.extend([str(x).strip() for x in loaded if str(x).strip()])
        elif isinstance(loaded, dict):
            arr = loaded.get("keys", [])
            if isinstance(arr, list):
                keys.extend([str(x).strip() for x in arr if str(x).strip()])
        else:
            # 纯文本一行一个 key
            keys.extend([ln.strip() for ln in text.splitlines() if ln.strip()])

    # 去重保序
    dedup = []
    seen = set()
    for k in keys:
        if k not in seen:
            dedup.append(k)
            seen.add(k)
    return dedup


def _split_range(start: int, end: int, n: int) -> List[Tuple[int, int]]:
    total = max(0, end - start)
    if total <= 0 or n <= 0:
        return []
    q, r = divmod(total, n)
    chunks = []
    cur = start
    for i in range(n):
        sz = q + (1 if i < r else 0)
        nxt = cur + sz
        chunks.append((cur, nxt))
        cur = nxt
    return [c for c in chunks if c[0] < c[1]]


def main():
    parser = argparse.ArgumentParser(description="多 API Key 并行生成 CBT 对话数据（按 client index 平均切分）")
    parser.add_argument("--batch-config", type=str, default=str(DEFAULT_BATCH_CONFIG), help="批量配置文件路径")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="基础配置文件路径")
    parser.add_argument("--keys", type=str, default="", help="逗号分隔的 API keys")
    parser.add_argument("--keys-file", type=str, default="", help="API keys 文件（txt/yaml）")
    parser.add_argument("--max-workers", type=int, default=0, help="最大并发进程数，0 表示等于 key 数")
    parser.add_argument("--python-bin", type=str, default="", help="用于启动 interaction.py 的 Python")
    parser.add_argument("--log-dir", type=str, default="", help="worker 日志目录，默认 runs/batch_logs/<ts>")
    args = parser.parse_args()

    batch_cfg_path = Path(args.batch_config).resolve()
    batch_cfg = _load_yaml(batch_cfg_path) if batch_cfg_path.exists() else {}

    config_path_raw = str(batch_cfg.get("config_path", "")).strip() if isinstance(batch_cfg, dict) else ""
    cfg_path = Path(config_path_raw).resolve() if config_path_raw else Path(args.config).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"config 不存在: {cfg_path}")

    os.chdir(BASE_DIR.parent)
    config = _load_yaml(cfg_path)
    hyper = config.get("hyperparameters", {}) if isinstance(config, dict) else {}
    start_idx = int(hyper.get("start_client_index", 0))
    end_idx = int(hyper.get("end_client_index", 0))
    if end_idx <= start_idx:
        raise ValueError(f"client 范围无效: start={start_idx}, end={end_idx}")

    keys_file_raw = str(batch_cfg.get("keys_file", "")).strip() if isinstance(batch_cfg, dict) else ""
    if keys_file_raw and not Path(keys_file_raw).is_absolute():
        keys_file_raw = str((batch_cfg_path.parent / keys_file_raw).resolve())
    keys_file = args.keys_file.strip() or keys_file_raw

    keys_list = batch_cfg.get("keys", []) if isinstance(batch_cfg, dict) else []
    keys = _load_keys(args.keys, keys_file, keys_list=keys_list)
    if not keys and os.getenv("OPENAI_API_KEY"):
        keys = [os.environ["OPENAI_API_KEY"]]
    if not keys:
        raise ValueError("未读取到可用 key，请通过 --keys 或 --keys-file 提供。")

    cfg_max_workers_raw = batch_cfg.get("max_workers", 0) if isinstance(batch_cfg, dict) else 0
    try:
        cfg_max_workers = int(cfg_max_workers_raw)
    except Exception:
        cfg_max_workers = 0
    max_workers = args.max_workers if args.max_workers and args.max_workers > 0 else cfg_max_workers
    worker_cap = max_workers if max_workers and max_workers > 0 else len(keys)
    worker_count = max(1, min(len(keys), worker_cap, end_idx - start_idx))

    keys_used = keys[:worker_count]
    chunks = _split_range(start_idx, end_idx, worker_count)

    ts = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    default_log_dir = BASE_DIR.parent / "runs" / "batch_logs" / ts
    cfg_log_dir = str(batch_cfg.get("log_dir", "")).strip() if isinstance(batch_cfg, dict) else ""
    log_dir_raw = args.log_dir.strip() or cfg_log_dir
    log_dir = Path(log_dir_raw).resolve() if log_dir_raw else default_log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    tmp_cfg_dir = log_dir / "worker_configs"
    tmp_cfg_dir.mkdir(parents=True, exist_ok=True)

    print("[*] 并行批量生成启动")
    print(f"    - config: {cfg_path}")
    print(f"    - client 范围: [{start_idx}, {end_idx})")
    print(f"    - keys 总数: {len(keys)}")
    print(f"    - 实际并发: {worker_count}")
    print(f"    - 日志目录: {log_dir}")

    procs = []
    meta_rows = []

    for i, ((s, e), key) in enumerate(zip(chunks, keys_used), start=1):
        worker_cfg = copy.deepcopy(config)
        worker_cfg.setdefault("llm", {})
        worker_env = {**os.environ, "OPENAI_API_KEY": key}
        worker_cfg["llm"].pop("api_key", None)
        for field, name in (("base_url", "OPENAI_BASE_URL"), ("model", "OPENAI_MODEL")):
            value = worker_cfg["llm"].pop(field, None)
            if value:
                worker_env[name] = str(value)
        worker_cfg.setdefault("hyperparameters", {})
        worker_cfg["hyperparameters"]["start_client_index"] = int(s)
        worker_cfg["hyperparameters"]["end_client_index"] = int(e)

        run_id = str(worker_cfg.get("output", {}).get("run_id", "") or "").strip()
        worker_run_id = f"{run_id}_w{i}" if run_id else f"batch_{ts}_w{i}"
        worker_cfg.setdefault("output", {})
        worker_cfg["output"]["run_id"] = worker_run_id

        cfg_out = tmp_cfg_dir / f"worker_{i}.yaml"
        with cfg_out.open("w", encoding="utf-8") as f:
            yaml.safe_dump(worker_cfg, f, allow_unicode=True, sort_keys=False)

        log_path = log_dir / f"worker_{i}.log"
        log_fp = log_path.open("w", encoding="utf-8")

        python_bin = str(batch_cfg.get("python_bin", "")).strip() if isinstance(batch_cfg, dict) else ""
        py_exec = args.python_bin.strip() or python_bin or sys.executable
        cmd = [py_exec, str(INTERACTION_PY), "--config", str(cfg_out)]
        p = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, cwd=str(BASE_DIR.parent), env=worker_env)

        meta = {
            "worker": i,
            "pid": p.pid,
            "start_client_index": s,
            "end_client_index": e,
            "config": str(cfg_out),
            "log": str(log_path),
            "cmd": cmd,
        }
        procs.append((p, log_fp, meta))
        meta_rows.append(meta)
        print(f"    - worker{i}: range=[{s},{e}), pid={p.pid}")

    status = []
    failed = False
    for p, log_fp, meta in procs:
        rc = p.wait()
        log_fp.close()
        row = dict(meta)
        row["returncode"] = rc
        status.append(row)
        if rc != 0:
            failed = True

    status_path = log_dir / "status.json"
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 并行任务完成 ===")
    for row in status:
        mark = "OK" if row["returncode"] == 0 else "FAIL"
        print(
            f"[{mark}] worker{row['worker']} range=[{row['start_client_index']},{row['end_client_index']}) "
            f"log={row['log']}"
        )
    print(f"[*] 状态文件: {status_path}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
