#!/usr/bin/env python3
from pathlib import Path

from eval_common import (
    TextLoraGenerator,
    build_base_parser,
    common_gold_context,
    run_homework_eval,
    runtime_params,
)


def main():
    parser = build_base_parser("Evaluate homework_lora with real LoRA replay.")
    args = parser.parse_args()
    ctx = common_gold_context(args)
    spec = ctx["spec"]

    model_path = spec.get("models", {}).get("homework_lora")
    base_model_path = spec.get("models", {}).get("text_base_model")
    max_new_tokens, temperature = runtime_params(spec, "homework")

    generator = TextLoraGenerator(
        base_model_path=base_model_path,
        lora_path=model_path,
        runtime_cfg=spec.get("runtime", {}),
    )

    output_path = Path(args.output)
    summary, generations_path = run_homework_eval(
        ctx=ctx,
        generator=generator,
        output_path=output_path,
        save_generations=args.save_generations,
    )

    print("[Homework Eval] 完成")
    print(f"- output: {output_path}")
    print(f"- generations: {generations_path}")
    print(f"- model_path: {model_path}")
    print(f"- generated_rows(prompt_to_reference_homework_only): {summary['generation']['generated_rows']}")
    print(f"- embedding_cosine_similarity: {summary['metrics']['homework_agent']['embedding_cosine_similarity']}")
    print(f"- evaluated_rows: {summary['metrics']['homework_agent']['evaluated_rows']}")


if __name__ == "__main__":
    main()
