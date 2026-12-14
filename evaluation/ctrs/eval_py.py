import runpy
import time
from pathlib import Path

import yaml


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LAUNCH_CFG = BASE_DIR / "ctrs_eval_launch.yaml"


ALL_SCRIPTS = [
    "ctrs_eval_人际.py",
    "ctrs_eval_关注.py",
    "ctrs_eval_合作.py",
    "ctrs_eval_引导.py",
    "ctrs_eval_理解.py",
    "ctrs_eval_策略.py",
]


def load_launch_cfg(path: Path):
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def resolve_scripts(cfg: dict):
    mode = str(cfg.get("mode", "all")).strip().lower()
    if mode == "single":
        s = str(cfg.get("single_script", "")).strip()
        return [s] if s else []
    if mode == "list":
        arr = cfg.get("script_list", [])
        if not isinstance(arr, list):
            return []
        return [str(x).strip() for x in arr if str(x).strip()]
    return list(ALL_SCRIPTS)


def main():
    cfg = load_launch_cfg(DEFAULT_LAUNCH_CFG)
    scripts = resolve_scripts(cfg)
    try:
        sleep_seconds = max(0.0, float(cfg.get("sleep_seconds", 0)))
    except Exception:
        sleep_seconds = 0.0

    if not scripts:
        print("[错误] 没有可执行脚本，请检查 ctrs_eval_launch.yaml。")
        return

    print(f"[*] 将执行 {len(scripts)} 个评估脚本。")
    for idx, name in enumerate(scripts, start=1):
        script_path = BASE_DIR / name
        if not script_path.exists():
            print(f"[跳过] 文件不存在: {script_path}")
            continue
        print(f"\n=== [{idx}/{len(scripts)}] 开始执行: {name} ===")
        runpy.run_path(str(script_path), run_name="__main__")
        if sleep_seconds > 0 and idx < len(scripts):
            time.sleep(sleep_seconds)

    print("\n=== 全部评估脚本执行完成 ===")


if __name__ == "__main__":
    main()
