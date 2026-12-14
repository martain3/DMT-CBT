#!/usr/bin/env python3
from pathlib import Path

from eval_common import (
    TextLoraGenerator,
    build_base_parser,
    common_gold_context,
    run_tool_eval,
    runtime_params,
)


def main():
    parser = build_base_parser("Evaluate tool_lora with real LoRA replay.")
    args = parser.parse_args()
    ctx = common_gold_context(args)
    spec = ctx["spec"]

    model_path = spec.get("models", {}).get("tool_lora")
    base_model_path = spec.get("models", {}).get("text_base_model")
    max_new_tokens, temperature = runtime_params(spec, "tool")

    generator = TextLoraGenerator(
        base_model_path=base_model_path,
        lora_path=model_path,
        runtime_cfg=spec.get("runtime", {}),
    )

    output_path = Path(args.output)
    summary, generations_path = run_tool_eval(
        ctx=ctx,
        generator=generator,
        output_path=output_path,
        save_generations=args.save_generations,
    )

    print("[Tool Eval] 完成")
    print(f"- output: {output_path}")
    print(f"- generations: {generations_path}")
    print(f"- model_path: {model_path}")
    print(f"- generated_rows(train_like_llm_called_only): {summary['generation']['generated_rows']}")
    print(f"- 3class_accuracy: {summary['metrics']['tool']['3class_accuracy']}")
    print(f"- macro_f1: {summary['metrics']['tool']['macro_f1']}")
    print(f"- tool_id_accuracy: {summary['metrics']['tool']['tool_id_accuracy']}")


if __name__ == "__main__":
    main()
