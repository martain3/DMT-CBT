#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run real MESC cases through the actual our_session_pic model stack.

This is an adapter, not a new prompt. It reuses the original prompts and agent
calls from `framework/multimodal`:
  - therapist_prompt
  - strategy_prompt
  - tool_prompt_trigger / tool_prompt_over
  - local_router/API call_llm(agent_name=...)

The only adaptation is replacing the simulated Client Agent with a real MESC
client utterance and its translated visual/nonverbal cue.
"""

import json
import os
import sys
import argparse
from pathlib import Path

OUR_DIR = Path(__file__).resolve().parents[2] / 'framework/multimodal'
if str(OUR_DIR) not in sys.path:
    sys.path.insert(0, str(OUR_DIR))

# The full our_session_pic stack may run with local_router and therefore does
# not need the OpenAI package at runtime, but function.py imports it at module
# load time. Keep the adapter non-invasive by stubbing only when the package is
# absent. API mode should be run in an environment with openai installed.
try:
    import openai  # noqa: F401
except ModuleNotFoundError:
    import types

    openai_stub = types.ModuleType('openai')

    class _MissingOpenAI:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                'openai package is not installed; use local_router or install openai for API mode'
            )

    openai_stub.OpenAI = _MissingOpenAI
    sys.modules['openai'] = openai_stub

from function import (  # noqa: E402
    load_config,
    load_prompts,
    load_tool_library,
    setup_llm_from_config,
    build_session_playbook,
    render_stage_instruction,
    format_dialogue,
    format_patient_emotion_action,
    retrieve_available_tools_rag,
    call_llm,
    parse_xml_client,
    parse_json_safe,
    normalize_tool_id,
    load_tool_desc_map_from_library,
)

ROOT = Path(__file__).resolve().parents[2] / "runs/external"
CONFIG_PATH = OUR_DIR / 'config.yaml'

# Choose the closest native CBT session-step for each real-case snippet.
# These are not new instructions; they index the existing session.yaml playbook.
CASE_STAGE_MAP = {
    'D0_U13': {
        'session_num': 2,
        'step_num': 5,
        'reason': '来访者难以继续谈话，先询问/承接当前情绪状态。',
        'force_tool': False,
    },
    'D657_U20': {
        'session_num': 2,
        'step_num': 16,
        'reason': '来访者要求治疗师直接给结论，适合探索此刻自动思维；同时允许工具代理判断是否用情绪评估。',
        'force_tool': True,
    },
    'D210_U17': {
        'session_num': 3,
        'step_num': 3,
        'reason': '来访者把焦点转向治疗师，适合议程/治疗关系澄清。',
        'force_tool': False,
    },
    'D433_U26': {
        'session_num': 2,
        'step_num': 12,
        'reason': '来访者寻求直接建议，适合把模糊求助转化为具体行为计划。',
        'force_tool': False,
    },
    'D591_U23': {
        'session_num': 3,
        'step_num': 17,
        'reason': '来访者围绕决策和休息时间反复寻求建议，适合行为实验/家庭作业类工具。',
        'force_tool': True,
    },
    'D359_U20': {
        'session_num': 3,
        'step_num': 3,
        'reason': '来访者出现防御和暂停需求，适合先确认议程/节奏。',
        'force_tool': False,
    },
}


def case_id(case):
    return f"D{case['dialogue_id']}_U{case['utterance_id']}"


def parse_context_window(text):
    turns = []
    for part in str(text or '').split(' | '):
        part = part.strip()
        if not part or '：' not in part:
            continue
        role, content = part.split('：', 1)
        role = role.strip()
        if role in {'治疗师', 'Therapist'}:
            turns.append({'role': 'Therapist', 'content': content.strip()})
        elif role in {'来访者', 'Client'}:
            turns.append({'role': 'Client', 'content': content.strip()})
    return turns


def load_face_quality(path):
    if path.exists():
        return {x.get('case_id'): x for x in json.loads(path.read_text(encoding='utf-8'))}
    return {}


def build_visual_action(case, face_quality):
    # Prefer speaker-specific MESC visual clue. Append DeepFace only when frame quality is reliable.
    emotion = str(case.get('emotion', 'neutral') or 'neutral')
    visual = str(case.get('visual_description_zh', '') or '').strip()
    parts = []
    if visual:
        parts.append(visual)
    fq = face_quality.get(case_id(case), {}) if isinstance(face_quality, dict) else {}
    status = fq.get('quality_status', '')
    if status in {'recommended_single_face', 'usable_but_no_eye_landmarks'}:
        parts.append(
            f"DeepFace 单脸检测结果：{fq.get('deepface_dominant_emotion', '')}；"
            f"检测质量：{status}。"
        )
    elif status:
        parts.append(f"视频帧自动表情检测质量标记：{status}，仅作人工参考。")
    act = '；'.join(p for p in parts if p) or '无明显动作'
    return format_patient_emotion_action(emotion, act)


def choose_tool_before_response(case, prompts, tool_library, current_stage, stage_instruction, dialogue, cfg, session_num, step_num):
    """Run the original Tool Agent before the therapist response for external snippets.

    In the full simulator, the tool controller runs after a generated client turn
    and affects subsequent therapist turns. For a fixed real snippet, the latest
    client turn is already observed, so this adapter performs the same routing
    before generating the next therapist response.
    """
    available = retrieve_available_tools_rag(
        current_stage_name=current_stage['name'],
        tool_library=tool_library,
        current_stage_instruction=stage_instruction,
        latest_client_reply=case.get('client_utterance_zh', ''),
        session_num=session_num,
        step_num=step_num,
        tool_selection_cfg=cfg,
    )
    tool_data = {'tool_action': 'none', 'tool': 'null', 'guard_reason': 'no_candidate'}
    tool_prompt = ''
    tool_raw = ''
    active_tool = None
    if not available:
        return active_tool, available, tool_data, tool_prompt, tool_raw

    tool_template = prompts.get('tool_prompt_trigger') or prompts.get('tool_prompt', '')
    tool_prompt = tool_template.format(
        current_stage=current_stage['name'],
        expected_next_stage='真实片段后的下一步回应',
        active_tool='null',
        available_tools=str(available),
        dialogue=dialogue,
    )
    tool_raw = call_llm(tool_prompt, agent_name='tool')
    parsed = parse_json_safe(tool_raw)
    if isinstance(parsed, dict):
        tool_data = parsed
    action = str(tool_data.get('tool_action', 'none')).strip().lower()
    if action != 'trigger':
        tool_data['tool_action'] = 'none'
        tool_data.setdefault('tool', 'null')
        return active_tool, available, tool_data, tool_prompt, tool_raw

    candidate_ids = {str(x.get('id')) for x in available}
    requested = str(tool_data.get('tool', '')).strip()
    if requested not in candidate_ids:
        tool_data = {'tool_action': 'none', 'tool': 'null', 'guard_reason': f'invalid_trigger_tool:{requested}'}
        return active_tool, available, tool_data, tool_prompt, tool_raw

    for t in tool_library:
        if str(t.get('tool_id', '')) == requested:
            active_tool = t
            break
    if active_tool is None:
        tool_data = {'tool_action': 'none', 'tool': 'null', 'guard_reason': 'tool_not_found_in_library'}
    return active_tool, available, tool_data, tool_prompt, tool_raw


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default=str(ROOT / 'selected_cases_zh.json'))
    ap.add_argument('--face-quality', default=str(ROOT / 'face_quality_summary.json'))
    ap.add_argument('--output-prefix', default='our_session_pic_real_case_outputs')
    return ap.parse_args()


def main():
    args = parse_args()
    cases_path = Path(args.input)
    face_quality_path = Path(args.face_quality)
    output_dir = Path('runs/external')
    output_dir.mkdir(parents=True, exist_ok=True)
    out_json = output_dir / f'{args.output_prefix}.json'
    out_md = output_dir / f'{args.output_prefix}.md'

    config = load_config(str(CONFIG_PATH))
    # Use the real configured model stack. If config says local_router, this calls the LoRA agents.
    setup_llm_from_config(config)
    paths_cfg = config.get('paths', {}) or {}
    prompts = load_prompts(paths_cfg.get('prompt_dir', 'framework/prompts'))
    tool_library = load_tool_library(paths_cfg.get('tool_dir', 'data/Toollib'))
    tool_desc_map = load_tool_desc_map_from_library(tool_library)
    tool_selection_cfg = dict(config.get('tool_selection', {}) or {})
    # For fixed real snippets, allow normal stage matching even when the training whitelist does not cover the chosen stage.
    tool_selection_cfg['whitelist_enabled'] = False

    cases = json.loads(cases_path.read_text(encoding='utf-8'))
    face_quality = load_face_quality(face_quality_path)
    outputs = []

    for case in cases:
        cid = case_id(case)
        default_stage_cfg = CASE_STAGE_MAP.get(
            cid,
            {'session_num': 2, 'step_num': 5, 'force_tool': False, 'reason': ''},
        )
        stage_cfg = {
            'session_num': case.get('adapter_session_num', default_stage_cfg['session_num']),
            'step_num': case.get('adapter_step_num', default_stage_cfg['step_num']),
            'force_tool': case.get('force_tool', default_stage_cfg.get('force_tool', False)),
            'reason': case.get('adapter_reason', default_stage_cfg.get('reason', '')),
        }
        session_num = int(stage_cfg['session_num'])
        step_num = int(stage_cfg['step_num'])
        playbook = build_session_playbook(prompts, session_prefix=f'session{session_num}')
        current_stage = playbook[step_num - 1]
        next_stage = playbook[step_num] if step_num < len(playbook) else {'name': '会谈结束'}

        current_state_ccd = {
            '情绪状态': case.get('emotion_zh', ''),
            '最新问题': case.get('client_utterance_zh', ''),
            '行为反应': case.get('visual_description_zh', ''),
        }
        stage_instruction = render_stage_instruction(
            raw_instruction=current_stage.get('therapist_instruction', ''),
            continuity_state={},
            current_state_ccd=current_state_ccd,
            extra_context={},
        )
        dialogue_history = parse_context_window(case.get('context_window_zh', ''))
        dialogue = format_dialogue(dialogue_history)
        patient_emotion_action = build_visual_action(case, face_quality)

        active_tool = None
        available_tools = []
        tool_data = {'tool_action': 'none', 'tool': 'null'}
        tool_prompt = ''
        tool_raw = ''
        if stage_cfg.get('force_tool'):
            active_tool, available_tools, tool_data, tool_prompt, tool_raw = choose_tool_before_response(
                case=case,
                prompts=prompts,
                tool_library=tool_library,
                current_stage=current_stage,
                stage_instruction=stage_instruction,
                dialogue=dialogue,
                cfg=tool_selection_cfg,
                session_num=session_num,
                step_num=step_num,
            )

        active_tool_key = normalize_tool_id(active_tool.get('tool_id')) if active_tool else ''
        therapist_prompt = prompts['therapist_prompt'].format(
            current_stage_instruction=stage_instruction,
            tool_therapist_instructions=active_tool.get('therapist_instructions') if active_tool else 'null',
            tool_usage_example=active_tool.get('usage_example', 'null') if active_tool else 'null',
            patient_emotion_action=patient_emotion_action,
            dialogue=dialogue,
        )
        therapist_raw = call_llm(therapist_prompt, agent_name='therapist')
        therapist_text = parse_xml_client(therapist_raw).get('res', '').strip() or therapist_raw.strip()

        # Run the original strategy controller after the generated response for interpretability.
        post_dialogue = format_dialogue(dialogue_history + [{'role': 'Therapist', 'content': therapist_text}])
        ext_target = current_stage.get('expected_extractions', '无')
        strategy_prompt = prompts['strategy_prompt'].format(
            current_stage=current_stage['name'],
            current_stage_instruction=stage_instruction,
            expected_next_stage=next_stage.get('name', '会谈结束'),
            current_state=json.dumps(current_state_ccd, ensure_ascii=False),
            tool_description=active_tool.get('content_description') if active_tool else '无',
            emotion_action=patient_emotion_action,
            dialogue=post_dialogue,
            expected_extractions=ext_target,
        )
        strategy_raw = call_llm(strategy_prompt, agent_name='strategy')
        strategy_data = parse_json_safe(strategy_raw)

        outputs.append({
            'case_id': cid,
            'source': {
                'season_episode': f"S{case['season']}E{case['episode']}",
                'time_span': f"{case['start_time']}--{case['end_time']}",
                'video_path': case.get('video_path', ''),
                'frame_hint': case.get(
                    'frame_path',
                    f"frames/*D{case['dialogue_id']}_U{case['utterance_id']}_mid.jpg",
                ),
                'crop_path': case.get('target_crop_path', ''),
            },
            'stage_adapter': {
                'session_num': session_num,
                'step_num': step_num,
                'stage_name': current_stage['name'],
                'stage_instruction': stage_instruction,
                'reason': stage_cfg.get('reason', ''),
            },
            'input': {
                'dialogue': dialogue_history,
                'patient_emotion_action': patient_emotion_action,
                'client_utterance_zh': case.get('client_utterance_zh', ''),
                'visual_description_zh': case.get('visual_description_zh', ''),
                'face_quality': face_quality.get(cid, {}),
                'original_next_therapist_zh': case.get('next_therapist_zh', ''),
            },
            'tool': {
                'available_tools': available_tools,
                'decision': tool_data,
                'active_tool_id': active_tool.get('tool_id') if active_tool else None,
                'active_tool_desc': tool_desc_map.get(active_tool_key, 'null') if active_tool_key else 'null',
                'prompt': tool_prompt,
                'raw_output': tool_raw,
            },
            'therapist': {
                'prompt': therapist_prompt,
                'raw_output': therapist_raw,
                'response': therapist_text,
            },
            'strategy': {
                'expected_extractions': ext_target,
                'prompt': strategy_prompt,
                'raw_output': strategy_raw,
                'parsed': strategy_data,
            },
        })
        print(f"{cid}: {therapist_text}")

    out_json.write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# our_session_pic Real Case Outputs\n\n']
    for x in outputs:
        lines.append(f"## {x['case_id']} ({x['source']['season_episode']}, {x['source']['time_span']})\n")
        lines.append(f"- Stage: S{x['stage_adapter']['session_num']}-Step{x['stage_adapter']['step_num']} {x['stage_adapter']['stage_name']}\n")
        lines.append(f"- Frame: {x['source'].get('frame_hint') or 'N/A'}\n")
        lines.append(f"- Face crop: {x['source'].get('crop_path') or 'N/A'}\n")
        lines.append(f"- Client: {x['input']['client_utterance_zh']}\n")
        lines.append(f"- Original therapist: {x['input'].get('original_next_therapist_zh') or '无直接下一句/片段中未给出'}\n")
        lines.append(f"- Tool: {x['tool'].get('active_tool_id') or 'none'}\n")
        lines.append(f"- our_session_pic: {x['therapist']['response']}\n\n")
    out_md.write_text(''.join(lines), encoding='utf-8')
    print(f'wrote {out_json}')
    print(f'wrote {out_md}')


if __name__ == '__main__':
    main()
