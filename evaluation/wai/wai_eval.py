import argparse
from pathlib import Path
from wai_eval_common import run_wai_eval

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("wai_eval_config.yaml")))
    args = parser.parse_args()
    print(run_wai_eval(eval_config_path=args.config).get("summary", {}))
