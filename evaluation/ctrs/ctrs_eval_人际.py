# Auto-generated from notebook.
# Source: ctrs_eval_人际.ipynb

# --- code cell 0 ---
import os
import json
import logging
import time
import requests
from openai import OpenAI


def get_respond(content):
    chat_completion = _CTRS_CLIENT.chat.completions.create(
        model=_CTRS_MODEL,
        messages=[
            {"role": "user", "content": f'''我想要你扮演评估员的角色。你将收到一份治疗师与来访者之间关于家庭作业布置的咨询会谈的记录。
            你的任务是根据给定的标准对治疗师进行评估。如果你认为治疗师的评分介于两个描述符之间，请选择中间的奇数（1、3、5）。
            请遵循以下步骤：1. 仔细阅读咨询会谈记录。2. 查看下面提供的评估问题和标准。3.在<think> </think> 中间给出思考过程，在<a> </a>中输出分数例如 <a> 1 </a>。
            评判标准：人际交往能力：
            0：治疗师人际交往能力较差。对患者表现出敌意、贬低或以其他方式具有破坏性。
            2：治疗师似乎并不具有破坏性，但存在严重的人际关系问题。有时，治疗师会显得不必要地不耐烦、冷漠、不真诚，或者难以传达自信和能力。
            4：治疗师表现出令人满意的温暖、关心、自信、真诚和专业精神。没有严重的人际关系问题。
            6：治疗师表现出最佳的温暖、关心、自信、真诚和专业精神，适合本次咨询中的这位特定患者。
            对话内容：{content}
            '''}
        ],

    )
    print(chat_completion.choices[0].message.content)
    return chat_completion.choices[0].message.content

# --- code cell 1 ---
from pathlib import Path
import json
import random
import re

from ctrs_eval_common import load_eval_config, load_project_dialogues, build_openai_client, build_eval_output_path

EVAL_CONFIG_PATH = "evaluation/ctrs/ctrs_eval_config.yaml"
eval_cfg = load_eval_config(EVAL_CONFIG_PATH)

DATASET_ROOT = eval_cfg.get("dataset_root", "data/DMTCorpus/eval/dialogues")
STYLE_ID = eval_cfg.get("style_id", None)
START_CLIENT_INDEX = eval_cfg.get("start_client_index")
END_CLIENT_INDEX = eval_cfg.get("end_client_index")
SESSION_NUMS = eval_cfg.get("session_nums")
SAMPLE_SIZE = eval_cfg.get("sample_size")
SEED = int(eval_cfg.get("seed", 42))
OUTPUT_DIR = Path(eval_cfg.get("output_dir", "evaluation/ctrs/results"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
_CTRS_CLIENT, _CTRS_MODEL = build_openai_client(EVAL_CONFIG_PATH)

rows = load_project_dialogues(
    dataset_root=DATASET_ROOT,
    style_id=STYLE_ID,
    start_client_index=START_CLIENT_INDEX,
    end_client_index=END_CLIENT_INDEX,
    session_nums=SESSION_NUMS,
)
sample_rows = rows

random.seed(SEED)
if SAMPLE_SIZE is not None and int(SAMPLE_SIZE) > 0 and int(SAMPLE_SIZE) < len(sample_rows):
    sample_rows = random.sample(sample_rows, int(SAMPLE_SIZE))

len(sample_rows)
data = [r["dialogue_text"] for r in sample_rows]

# --- code cell 2 ---
def get_json(res):
    # 使用正则提取 <a>[ ... ]</a> 中的内容
    if not isinstance(res, str):
        return None

    match = re.search(r'<a>(.*?)</a>', res, re.DOTALL)
    if not match:
        return None

    json_str = match.group(1).strip()
    if not json_str:
        return None

    return json_str

# --- code cell 3 ---
updated_all_dialogues = []
for idx, row in enumerate(sample_rows):
    dialogue = row["dialogue_text"]
    json_data = get_json(get_respond(dialogue))
    dialogue_entry = {
        "index": idx,
        "style_id": row.get("style_id"),
        "client_id": row.get("client_id"),
        "session_num": row.get("session_num"),
        "path": row.get("path"),
    }
    if json_data is not None:
        dialogue_entry.update({"INTERPERSONAL": json_data})
    else:
        dialogue_entry["index"] = -1 * idx
    updated_all_dialogues.append(dialogue_entry)

grouped = {}
for item in updated_all_dialogues:
    key = (item.get("style_id"), item.get("session_num"), item.get("client_id"))
    grouped.setdefault(key, []).append(item)

written_paths = []
for (style_id_value, session_num_value, clients_id), items in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
    output_path = build_eval_output_path(
        output_dir=str(OUTPUT_DIR),
        rubric_name="INTERPERSONAL",
        style_id=style_id_value,
        session_nums=session_num_value,
        clients_id=clients_id,
        start_client_index=START_CLIENT_INDEX,
        end_client_index=END_CLIENT_INDEX,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as file:
        json.dump(items, file, ensure_ascii=False, indent=4)
    written_paths.append(str(output_path))

print("written files:")
for wp in written_paths:
    print(wp)

# --- code cell 4 ---
result_data = []
for wp in written_paths:
    with open(wp, 'r', encoding='utf-8') as f:
        loaded = json.load(f)
        if isinstance(loaded, list):
            result_data.extend(loaded)

result_data[:3]

# --- code cell 5 ---
valid_scores = []
for row in result_data:
    if "INTERPERSONAL" not in row:
        continue
    try:
        valid_scores.append(int(str(row["INTERPERSONAL"]).strip()))
    except Exception:
        continue

(sum(valid_scores) / len(valid_scores)) if valid_scores else None
