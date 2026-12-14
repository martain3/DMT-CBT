#!/usr/bin/env python3
import json
import multiprocessing as mp
import os
import queue
import sys
import time
from pathlib import Path

from eval_common import (
    excluded_sessions,
    MultiLoraTextGenerator,
    common_gold_context,
    load_yaml_like_json,
    run_homework_eval,
    run_strategy_eval,
    run_tool_eval,
)


SCRIPT_DIR = Path(__file__).resolve().parent
SPEC_PATH = SCRIPT_DIR / "eval_spec.yaml"
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"


def iter_clients(start, end):
    return range(int(start), int(end))


def _expected_result_paths(results_dir: Path, style: int, client: int, enabled_agents):
    base_name = f"style{style}_client{client}"
    paths = []
    for agent in enabled_agents or []:
        json_path = results_dir / f"{agent}_lora_{base_name}.json"
        gen_path = results_dir / f"{agent}_lora_{base_name}_generations.jsonl"
        paths.extend([json_path, gen_path])
    return paths


def _is_job_complete(results_dir: Path, style: int, client: int, enabled_agents) -> bool:
    paths = _expected_result_paths(results_dir, style, client, enabled_agents)
    if not paths:
        return False
    return all(path.exists() for path in paths)


def load_batch_cfg(spec):
    hp = spec.get("hyperparameters", {}) or {}
    split = spec.get("split", {}) or {}
    runtime = spec.get("runtime", {}) or {}
    batch_eval = spec.get("batch_eval", {}) or {}

    source_root = str(
        hp.get("source_root", split.get("source_root", "data/DMTCorpus/eval/trajectories"))
    ).strip()
    style_ids = hp.get("style", split.get("style_ids", []))
    if isinstance(style_ids, int):
        style_ids = [style_ids]
    client_start = int(hp.get("start_client_index", split.get("client_start", 0)))
    client_end = int(hp.get("end_client_index", split.get("client_end", 0)))
    session_nums = hp.get("current_session", split.get("session_nums", [])) or []

    enabled_agents = batch_eval.get("enabled_agents", ["strategy", "tool", "homework"])
    gpu_ids = batch_eval.get("gpu_ids", [runtime.get("gpu_id", 0)])
    max_parallel = int(batch_eval.get("max_parallel", len(gpu_ids)))
    results_dir = Path(str(batch_eval.get("results_dir", DEFAULT_RESULTS_DIR)))

    return {
        "source_root": source_root,
        "style_ids": style_ids,
        "client_start": client_start,
        "client_end": client_end,
        "session_nums": session_nums,
        "enabled_agents": enabled_agents,
        "gpu_ids": gpu_ids,
        "max_parallel": max_parallel,
        "results_dir": results_dir,
    }


def make_args_obj(style, client, sessions, train_base_root, spec_path):
    class Args:
        pass

    args = Args()
    args.style = style
    args.client = client
    args.sessions = list(sessions)
    args.train_base_root = str(train_base_root)
    args.pred_process_root = ""
    args.pred_dataset_root = ""
    args.spec = str(spec_path)
    args.output = ""
    args.save_generations = None
    return args


def worker_loop(worker_idx, gpu_id, spec_path, task_queue, result_queue):
    try:
        spec = load_yaml_like_json(Path(spec_path))
        runtime_cfg = dict(spec.get("runtime", {}) or {})
        runtime_cfg["gpu_id"] = gpu_id
        runtime_cfg["device"] = "cuda"

        models = spec.get("models", {}) or {}
        adapter_paths = {
            "strategy": models.get("strategy_lora"),
            "tool": models.get("tool_lora"),
            "homework": models.get("homework_lora"),
        }
        adapter_paths = {k: v for k, v in adapter_paths.items() if v}

        print(
            f"[Worker-{worker_idx}] loading base model once on gpu={gpu_id} "
            f"with adapters={list(adapter_paths.keys())}"
        )
        generator = MultiLoraTextGenerator(
            base_model_path=models.get("text_base_model"),
            adapter_paths=adapter_paths,
            runtime_cfg=runtime_cfg,
        )
        result_queue.put(
            {
                "type": "worker_ready",
                "worker_idx": worker_idx,
                "gpu_id": gpu_id,
                "adapters": list(adapter_paths.keys()),
            }
        )

        while True:
            task = task_queue.get()
            if task is None:
                result_queue.put(
                    {"type": "worker_exit", "worker_idx": worker_idx, "gpu_id": gpu_id}
                )
                break

            style = task["style"]
            client = task["client"]
            sessions = task["sessions"]
            source_root = task["source_root"]
            enabled_agents = task["enabled_agents"]
            results_dir = Path(task["results_dir"])

            try:
                args = make_args_obj(style, client, sessions, source_root, spec_path)
                ctx = common_gold_context(args)
                base_name = f"style{style}_client{client}"
                payload = {
                    "type": "job_done",
                    "worker_idx": worker_idx,
                    "gpu_id": gpu_id,
                    "style": style,
                    "client": client,
                    "results": [],
                }

                if "strategy" in enabled_agents:
                    output = results_dir / f"strategy_lora_{base_name}.json"
                    summary, gen_path = run_strategy_eval(
                        ctx=ctx,
                        generator=generator,
                        output_path=output,
                        save_generations=str(output).replace(".json", "_generations.jsonl"),
                        adapter_name="strategy",
                    )
                    payload["results"].append(
                        {
                            "agent": "strategy",
                            "output": str(output),
                            "generations": str(gen_path),
                            "metrics": summary["metrics"],
                        }
                    )

                if "tool" in enabled_agents:
                    output = results_dir / f"tool_lora_{base_name}.json"
                    summary, gen_path = run_tool_eval(
                        ctx=ctx,
                        generator=generator,
                        output_path=output,
                        save_generations=str(output).replace(".json", "_generations.jsonl"),
                        adapter_name="tool",
                    )
                    payload["results"].append(
                        {
                            "agent": "tool",
                            "output": str(output),
                            "generations": str(gen_path),
                            "metrics": summary["metrics"],
                        }
                    )

                if "homework" in enabled_agents:
                    output = results_dir / f"homework_lora_{base_name}.json"
                    summary, gen_path = run_homework_eval(
                        ctx=ctx,
                        generator=generator,
                        output_path=output,
                        save_generations=str(output).replace(".json", "_generations.jsonl"),
                        adapter_name="homework",
                    )
                    payload["results"].append(
                        {
                            "agent": "homework",
                            "output": str(output),
                            "generations": str(gen_path),
                            "metrics": summary["metrics"],
                        }
                    )

                result_queue.put(payload)
            except Exception as exc:
                result_queue.put(
                    {
                        "type": "job_failed",
                        "worker_idx": worker_idx,
                        "gpu_id": gpu_id,
                        "style": style,
                        "client": client,
                        "error": repr(exc),
                    }
                )
    except Exception as exc:
        result_queue.put(
            {
                "type": "worker_failed",
                "worker_idx": worker_idx,
                "gpu_id": gpu_id,
                "error": repr(exc),
            }
        )


def main():
    spec = load_yaml_like_json(SPEC_PATH)
    cfg = load_batch_cfg(spec)

    if not cfg["style_ids"]:
        raise RuntimeError(f"eval_spec.yaml 缺少 hyperparameters.style: {SPEC_PATH}")
    if cfg["client_end"] <= cfg["client_start"]:
        raise RuntimeError(
            f"client 范围非法: start_client_index={cfg['client_start']}, "
            f"end_client_index={cfg['client_end']}"
        )
    if not cfg["session_nums"]:
        raise RuntimeError(f"eval_spec.yaml 缺少 hyperparameters.current_session: {SPEC_PATH}")
    if not cfg["gpu_ids"]:
        raise RuntimeError(f"eval_spec.yaml 缺少 batch_eval.gpu_ids: {SPEC_PATH}")

    results_dir = cfg["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    skipped_jobs = []
    excluded = excluded_sessions(cfg["source_root"])
    for style_id in cfg["style_ids"]:
        for client_id in iter_clients(cfg["client_start"], cfg["client_end"]):
            sessions = [n for n in cfg["session_nums"] if (style_id, client_id, n) not in excluded]
            if not sessions:
                continue
            if _is_job_complete(results_dir, style_id, client_id, cfg["enabled_agents"]):
                skipped_jobs.append(
                    {
                        "style": style_id,
                        "client": client_id,
                        "enabled_agents": list(cfg["enabled_agents"]),
                    }
                )
                continue
            tasks.append(
                {
                    "style": style_id,
                    "client": client_id,
                    "sessions": sessions,
                    "source_root": cfg["source_root"],
                    "enabled_agents": cfg["enabled_agents"],
                    "results_dir": str(results_dir),
                }
            )

    worker_gpu_ids = cfg["gpu_ids"][: max(1, min(cfg["max_parallel"], len(cfg["gpu_ids"])))]

    print("[Batch Eval Config]")
    print(f"- spec: {SPEC_PATH}")
    print(f"- source_root: {cfg['source_root']}")
    print(f"- style: {cfg['style_ids']}")
    print(f"- client_range: [{cfg['client_start']}, {cfg['client_end']})")
    print(f"- current_session: {cfg['session_nums']}")
    print(f"- enabled_agents: {cfg['enabled_agents']}")
    print(f"- gpu_ids: {cfg['gpu_ids']}")
    print(f"- worker_gpu_ids: {worker_gpu_ids}")
    print(f"- total_client_jobs: {len(tasks)}")
    print(f"- skipped_existing_jobs: {len(skipped_jobs)}")

    if skipped_jobs:
        skipped_pairs = [f"{x['style']}/{x['client']}" for x in skipped_jobs]
        print(f"- skipped style/client: {skipped_pairs}")

    if not tasks:
        summary = {
            "spec": str(SPEC_PATH),
            "source_root": cfg["source_root"],
            "style_ids": cfg["style_ids"],
            "client_start": cfg["client_start"],
            "client_end": cfg["client_end"],
            "session_nums": cfg["session_nums"],
            "enabled_agents": cfg["enabled_agents"],
            "gpu_ids": cfg["gpu_ids"],
            "worker_gpu_ids": worker_gpu_ids,
            "total_client_jobs": 0,
            "finished_jobs": 0,
            "success_jobs": 0,
            "skipped_jobs": skipped_jobs,
            "failures": [],
            "results": [],
            "worker_events": [],
            "runtime_seconds": 0.0,
        }
        summary_path = results_dir / "batch_eval_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n[Batch Eval Done]")
        print(f"- summary: {summary_path}")
        print("- no pending jobs")
        return

    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()

    for task in tasks:
        task_queue.put(task)
    for _ in worker_gpu_ids:
        task_queue.put(None)

    workers = []
    for worker_idx, gpu_id in enumerate(worker_gpu_ids):
        proc = ctx.Process(
            target=worker_loop,
            args=(worker_idx, gpu_id, str(SPEC_PATH), task_queue, result_queue),
            daemon=False,
        )
        proc.start()
        workers.append(proc)

    finished_jobs = 0
    failures = []
    results = []
    worker_events = []
    start_ts = time.time()

    while finished_jobs < len(tasks):
        try:
            event = result_queue.get(timeout=30)
        except queue.Empty:
            alive = [p.is_alive() for p in workers]
            print(f"[Batch Eval] waiting... finished_jobs={finished_jobs}/{len(tasks)} alive={alive}")
            continue

        etype = event.get("type")
        if etype in {"worker_ready", "worker_exit", "worker_failed"}:
            worker_events.append(event)
            if etype == "worker_failed":
                failures.append(event)
                print(
                    f"[Worker Failed] worker={event['worker_idx']} gpu={event['gpu_id']} "
                    f"error={event['error']}"
                )
            elif etype == "worker_ready":
                print(
                    f"[Worker Ready] worker={event['worker_idx']} gpu={event['gpu_id']} "
                    f"adapters={event['adapters']}"
                )
            elif etype == "worker_exit":
                print(f"[Worker Exit] worker={event['worker_idx']} gpu={event['gpu_id']}")
            continue

        if etype == "job_done":
            finished_jobs += 1
            results.append(event)
            print(
                f"[Job Done] {finished_jobs}/{len(tasks)} | worker={event['worker_idx']} "
                f"gpu={event['gpu_id']} style={event['style']} client={event['client']}"
            )
        elif etype == "job_failed":
            finished_jobs += 1
            failures.append(event)
            print(
                f"[Job Failed] {finished_jobs}/{len(tasks)} | worker={event['worker_idx']} "
                f"gpu={event['gpu_id']} style={event['style']} client={event['client']} "
                f"error={event['error']}"
            )

    for proc in workers:
        proc.join(timeout=10)

    summary = {
        "spec": str(SPEC_PATH),
        "source_root": cfg["source_root"],
        "style_ids": cfg["style_ids"],
        "client_start": cfg["client_start"],
        "client_end": cfg["client_end"],
        "session_nums": cfg["session_nums"],
        "enabled_agents": cfg["enabled_agents"],
        "gpu_ids": cfg["gpu_ids"],
        "worker_gpu_ids": worker_gpu_ids,
        "total_client_jobs": len(tasks),
        "finished_jobs": finished_jobs,
        "success_jobs": len(tasks) - len(failures),
        "skipped_jobs": skipped_jobs,
        "failures": failures,
        "results": results,
        "worker_events": worker_events,
        "runtime_seconds": time.time() - start_ts,
    }
    summary_path = results_dir / "batch_eval_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n[Batch Eval Done]")
    print(f"- summary: {summary_path}")
    print(f"- success_jobs: {summary['success_jobs']}")
    print(f"- failures: {len(failures)}")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
