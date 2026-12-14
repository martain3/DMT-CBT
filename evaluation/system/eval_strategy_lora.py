#!/usr/bin/env python3
from pathlib import Path

from eval_common import (
    TextLoraGenerator,
    build_base_parser,
    common_gold_context,
    run_strategy_eval,
    runtime_params,
)


def main():
    parser = build_base_parser("Evaluate strategy_lora with real LoRA replay.")
    args = parser.parse_args()
    ctx = common_gold_context(args)
    spec = ctx["spec"]

    model_path = spec.get("models", {}).get("strategy_lora")
    base_model_path = spec.get("models", {}).get("text_base_model")
    max_new_tokens, temperature = runtime_params(spec, "strategy")

    generator = TextLoraGenerator(
        base_model_path=base_model_path,
        lora_path=model_path,
        runtime_cfg=spec.get("runtime", {}),
    )

    output_path = Path(args.output)
    summary, generations_path = run_strategy_eval(
        ctx=ctx,
        generator=generator,
        output_path=output_path,
        save_generations=args.save_generations,
    )

    print("[Strategy Eval] 完成")
    print(f"- output: {output_path}")
    print(f"- generations: {generations_path}")
    print(f"- model_path: {model_path}")
    print(f"- generated_rows: {summary['generation']['generated_rows']}")
    print(f"- accuracy: {summary['metrics']['strategy_agent']['accuracy']}")
    print(f"- f1: {summary['metrics']['strategy_agent']['f1']}")
    print(f"- final_state_ccd_cosine: {summary['metrics']['final_state_ccd']['embedding_cosine_similarity']}")


if __name__ == "__main__":
    main()
