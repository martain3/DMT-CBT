import argparse
from pathlib import Path
from panas_eval_common import run_panas_eval

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("panas_eval_config.yaml")))
    args = parser.parse_args()
    print(run_panas_eval(eval_config_path=args.config).get("summary", {}))
