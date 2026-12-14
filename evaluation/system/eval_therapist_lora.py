#!/usr/bin/env python3
from pathlib import Path

from eval_common import (
    build_base_parser,
    common_context,
    metric_therapist,
    resolve_similarity_model_path,
    write_result,
)


def main():
    parser = build_base_parser("Evaluate therapist_lora with offline aligned outputs.")
    args = parser.parse_args()
    ctx = common_context(args)
    similarity_model_path = resolve_similarity_model_path(ctx["spec"])

    summary = {
        "agent": "therapist_lora",
        "model_path": ctx["spec"].get("models", {}).get("therapist_lora"),
        "alignment": {
            "aligned_turns": len(ctx["pairs"]),
            "missing_pred_rows": ctx["missing_pred_rows"],
        },
        "metrics": {
            "therapist": metric_therapist(ctx["pairs"], similarity_model_path),
        },
        "by_session": {},
    }

    for session_num, pairs in sorted(ctx["by_session"].items()):
        summary["by_session"][str(session_num)] = {
            "turns": len(pairs),
            "therapist": {
                k: v for k, v in metric_therapist(pairs, similarity_model_path).items() if k != "rows"
            },
        }

    output_path = Path(args.output)
    write_result(output_path, summary)
    print("[Therapist Eval] 完成")
    print(f"- output: {output_path}")
    print(f"- model_path: {summary['model_path']}")
    print(f"- aligned_turns: {summary['alignment']['aligned_turns']}")
    print(
        f"- embedding_cosine_similarity: "
        f"{summary['metrics']['therapist']['embedding_cosine_similarity']}"
    )
    print("  note: 当前是离线 BGE 文本相似度，不是专家评测。")


if __name__ == "__main__":
    main()
