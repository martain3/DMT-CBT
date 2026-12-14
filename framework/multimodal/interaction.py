# framework/multimodal/interaction.py
import argparse
import json
import os
from function import (
    load_config, load_prompts, load_all_clients, load_tool_library, get_style_from_config,
    build_session_playbook, retrieve_available_tools_rag, call_llm, parse_xml_client,
    parse_json_safe, format_dialogue, normalize_client_profile, setup_llm_from_config,
    pick_situation_for_session, sample_incongruence, apply_incongruence, get_phase_for_stage_step,
    precompute_tool_and_stage_embeddings, ensure_parent_dir, append_jsonl, write_json, utc_ts,
    build_client_turn_log_path, build_client_train_base_path, build_client_dataset_path,
    build_client_dataset_compair_path, build_client_summary_path, build_client_continuity_path, to_training_dataset_record,
    windowed_history, get_style_id_from_config, get_style_ids_from_config, is_extraction_bleed, retry_targeted_extraction,
    build_output_paths, build_session_continuity_state, render_stage_instruction,
    load_continuity_state, save_continuity_state, extract_prev_state_from_continuity,
    get_latest_client_reply, build_reference_homework, precompute_homework_embeddings,
    load_tool_desc_map_from_library, normalize_tool_id, build_compair_patient_emotion_action,
    parse_session_sequence, format_patient_emotion_action, init_pic_retrieval_from_config,
    select_client_image
)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
CONFIG_YAML_PATH = os.path.join(BASE_DIR, "config.yaml")


def run_single_session(
    client_profile,
    session_playbook,
    prompts,
    tool_library,
    selected_style,
    selected_style_id,
    session_num=1,
    incongruence_cfg=None,
    tool_selection_cfg=None,
    homework_selection_cfg=None,
    stage_flow_cfg=None,
    output_paths=None,
    continuity_state=None
):
    """执行单个患者的一整次会话"""
    # 如果 JSON 里没有 id 字段，默认给个基于索引的名字
    client_id = client_profile.get("id", "Unknown_Client")
    
    # 状态初始化
    dialogue_history = []
    # 仅记录“本 session 内”提取出的中间状态（供 strategy 使用）
    current_state_ccd = {}
    active_tool_full_obj = None # 保存完整的工具 JSON 对象
    latest_patient_emotion_action = "无"
    recent_incongruent_acts = []
    current_step_index = 0
    turn_count = 0
    incongruence_cfg = incongruence_cfg or {}
    tool_selection_cfg = tool_selection_cfg or {}
    homework_selection_cfg = homework_selection_cfg or {}
    stage_flow_cfg = stage_flow_cfg or {}
    output_paths = output_paths or {}
    # 上一 session 注入状态：只读，只用于 therapist 指令渲染
    continuity_state = dict(continuity_state or {})
    turn_log_enabled = bool(output_paths.get("turn_log_enabled", False))
    turn_log_path = output_paths.get("turn_log_path")
    train_base_enabled = bool(output_paths.get("train_base_enabled", False))
    train_base_path = output_paths.get("train_base_path")
    timeout_advance_enabled = bool(stage_flow_cfg.get("timeout_advance_enabled", True))
    max_total_turns = stage_flow_cfg.get("max_total_turns", 30)
    max_turns_per_stage = stage_flow_cfg.get("max_turns_per_stage", 3)
    max_tool_turns = stage_flow_cfg.get("max_tool_turns", 4)
    history_window_messages = stage_flow_cfg.get("history_window_messages", 0)
    try:
        max_total_turns = max(1, int(max_total_turns))
    except (TypeError, ValueError):
        max_total_turns = 30
    try:
        max_turns_per_stage = max(1, int(max_turns_per_stage))
    except (TypeError, ValueError):
        max_turns_per_stage = 3
    try:
        max_tool_turns = max(1, int(max_tool_turns))
    except (TypeError, ValueError):
        max_tool_turns = 4
    try:
        history_window_messages = max(0, int(history_window_messages))
    except (TypeError, ValueError):
        history_window_messages = 0
    stage_turn_round = 0
    last_stage_index = -1
    active_tool_age = 0
    pending_stage_index = None
    pending_stage_extra_context = {}
    pending_reference_homework = ""
    pending_homework_candidates = []
    pending_homework_prompt = ""
    pending_homework_raw = ""
    pending_homework_parsed = {}
    datasets_compair_rows = []
    tool_desc_map = load_tool_desc_map_from_library(tool_library)
    latest_client_pic_path = ""

    while current_step_index < len(session_playbook) and turn_count < max_total_turns:
        turn_count += 1
        if current_step_index != last_stage_index:
            stage_turn_round = 1
            last_stage_index = current_step_index
        else:
            stage_turn_round += 1
        current_stage_info = session_playbook[current_step_index]
        expected_next_stage_name = session_playbook[current_step_index+1]['name'] if current_step_index + 1 < len(session_playbook) else "会谈结束"

        print(f"\n--- [Client: {client_id} | Turn {turn_count}] 阶段 {current_step_index+1}: {current_stage_info['name'][:15]}... ---")
        history_for_prompt = windowed_history(dialogue_history, history_window_messages)
        formatted_history = format_dialogue(history_for_prompt)
        active_tool_before = active_tool_full_obj['tool_id'] if active_tool_full_obj else None
        available_tools_filtered = []
        tool_data = {"tool_action": "none", "tool": "null"}
        strategy_data = {}
        therapist_p = ""
        therapist_raw = ""
        client_p = ""
        client_raw = ""
        strategy_p = ""
        strategy_res = ""
        tool_p = ""
        tool_res = ""
        tool_llm_called = False
        reference_homework = ""
        homework_candidates = []
        homework_prompt = ""
        homework_raw = ""
        homework_parsed = {}
        strategy_completed_this_turn = False
        advanced_from_stage_name = ""
        advanced_from_stage_index_1based = None
        state_before_turn = dict(current_state_ccd)
        # 渲染阶段指令时仅使用“上一轮已准备好的”补充上下文，避免影响本轮 strategy/tool。
        stage_extra_context = {}
        if pending_stage_index == current_step_index and isinstance(pending_stage_extra_context, dict):
            stage_extra_context = dict(pending_stage_extra_context)
            reference_homework = pending_reference_homework
            homework_candidates = list(pending_homework_candidates)
            homework_prompt = pending_homework_prompt
            homework_raw = pending_homework_raw
            homework_parsed = dict(pending_homework_parsed) if isinstance(pending_homework_parsed, dict) else {}
        stage_instruction_rendered = render_stage_instruction(
            raw_instruction=current_stage_info.get("therapist_instruction", ""),
            continuity_state=continuity_state,
            current_state_ccd=current_state_ccd,
            extra_context=stage_extra_context
        )

        # ==========================================
        # 1. Therapist 生成
        # ==========================================
        therapist_p = prompts['therapist_prompt'].format(
            current_stage_instruction=stage_instruction_rendered,
            tool_therapist_instructions=active_tool_full_obj['therapist_instructions'] if active_tool_full_obj else "null",
            tool_usage_example=active_tool_full_obj.get('usage_example', "null") if active_tool_full_obj else "null",
            patient_emotion_action=latest_patient_emotion_action,
            dialogue=formatted_history
        )
        therapist_raw = call_llm(
            therapist_p,
            agent_name="therapist",
            image_path=latest_client_pic_path,
        )
        therapist_text = parse_xml_client(therapist_raw).get("res", "（治疗师回复）")
        print(f"👩‍⚕️ 治疗师: {therapist_text}")
        dialogue_history.append({"role": "Therapist", "content": therapist_text})
        active_tool_key = normalize_tool_id(active_tool_before)
        datasets_compair_rows.append({
            "role": "assistant",
            "tool_use": tool_desc_map.get(active_tool_key, "null") if active_tool_key else "null",
            "content": therapist_text,
        })

        # ==========================================
        # 2. Client 生成与多模态
        # ==========================================
        if session_num == 1:
            client_p = prompts['client_prompt_1'].format(
                history=client_profile.get("history", ""),
                core_belief=client_profile.get("core_belief", ""),
                problem=client_profile.get("problem", ""),
                style=selected_style, # 【修改点】: 使用从 config.yaml 提取出的风格覆盖原有 profile
                tool_description=active_tool_full_obj['content_description'] if active_tool_full_obj else "无",
                dialogue=format_dialogue(windowed_history(dialogue_history, history_window_messages))
            )
        else:
            situation_data = pick_situation_for_session(client_profile, session_num)
            client_p = prompts['client_prompt_x'].format(
                history=client_profile.get("history", ""),
                core_belief=client_profile.get("core_belief", ""),
                intermediate_belief=situation_data.get("intermediate_belief", ""),
                strategies=situation_data.get("strategies", ""),
                situation=situation_data.get("situation", ""),
                automatic_thought=situation_data.get("automatic_thought", ""),
                emotion=situation_data.get("emotion", ""),
                behavior=situation_data.get("behavior", ""),
                style=selected_style,
                tool_description=active_tool_full_obj['content_description'] if active_tool_full_obj else "无",
                dialogue=format_dialogue(windowed_history(dialogue_history, history_window_messages))
            )
        client_raw = call_llm(client_p, agent_name="client")
        client_parsed = parse_xml_client(client_raw)
        stage_step = current_stage_info.get("step_id", current_step_index + 1)
        try:
            stage_step = int(stage_step)
        except (TypeError, ValueError):
            stage_step = current_step_index + 1
        phase = get_phase_for_stage_step(session_num, stage_step, incongruence_cfg.get("phase_constraints", {}))
        inc_decision = sample_incongruence(turn_count, incongruence_cfg, phase=phase)
        client_parsed, inc_decision = apply_incongruence(
            client_parsed,
            inc_decision,
            recent_acts=recent_incongruent_acts,
            dedup_window=incongruence_cfg.get("act_dedup_window", 6),
            emo_weights=incongruence_cfg.get("emo_sampling_weights", {}),
        )
        if inc_decision.get("triggered"):
            print(f"[*] 不一致信号注入: phase={phase} type={inc_decision.get('type')} strength={inc_decision.get('strength')} p={inc_decision.get('p_used')}")
            current_state_ccd["incongruence"] = {
                "turn": turn_count,
                "phase": phase,
                "type": inc_decision.get("type", ""),
                "strength": inc_decision.get("strength", "")
            }
        print(f"👤 来访者: {client_parsed['res']} [情绪:{client_parsed['emo']}, 动作:{client_parsed['act']}]")
        
        dialogue_history.append({"role": "Client", "content": client_parsed['res']})
        latest_patient_emotion_action = format_patient_emotion_action(
            client_parsed.get("emo", "neutral"),
            client_parsed.get("act", ""),
        )
        image_pick = select_client_image(
            style_id=selected_style_id,
            client_id=client_id,
            client_profile=client_profile,
            emo=client_parsed.get("emo", "neutral"),
            act=client_parsed.get("act", ""),
        )
        latest_client_pic_path = str(image_pick.get("pic_path", "") or "").strip()
        datasets_compair_rows.append({
            "role": "user",
            "patient_emotion_action": build_compair_patient_emotion_action(
                client_parsed.get("emo", ""),
                client_parsed.get("act", ""),
            ),
            "pic_path": latest_client_pic_path,
            "content": client_parsed.get("res", ""),
        })

        # 使用“治疗师+来访者”完整一轮后的历史做策略判断
        formatted_history = format_dialogue(windowed_history(dialogue_history, history_window_messages))

        # ==========================================
        # 3. Strategy Controller 评估状态与信息抽取
        # ==========================================
        ext_target = current_stage_info['expected_extractions']

        # strategy 只看本 session 的状态，避免把 prev_state 当作“本轮已提取”导致串味
        strategy_visible_state = current_state_ccd
        strategy_p = prompts['strategy_prompt'].format(
            current_stage=current_stage_info['name'],
            current_stage_instruction=stage_instruction_rendered,
            expected_next_stage=expected_next_stage_name,
            current_state=json.dumps(strategy_visible_state, ensure_ascii=False),
            tool_description=active_tool_full_obj['content_description'] if active_tool_full_obj else "无",
            emotion_action=latest_patient_emotion_action,
            dialogue=formatted_history,
            expected_extractions=ext_target
        )
        strategy_res = call_llm(strategy_p, agent_name="strategy")
        strategy_data = parse_json_safe(strategy_res)
        if not isinstance(strategy_data, dict):
            strategy_data = {"is_completed": False}

        if ext_target and ext_target != "无":
            extracted_value = strategy_data.get(ext_target)
            if extracted_value:
                if is_extraction_bleed(ext_target, extracted_value, current_state_ccd):
                    repaired = retry_targeted_extraction(
                        ext_target=ext_target,
                        stage_name=current_stage_info.get("name", ""),
                        stage_instruction=stage_instruction_rendered,
                        therapist_text=therapist_text,
                        client_text=client_parsed.get("res", ""),
                        current_state_ccd=current_state_ccd
                    )
                    if repaired:
                        extracted_value = repaired
                        strategy_data[ext_target] = repaired
                        strategy_data["extraction_repaired"] = True
                        print(f"[*] 策略大脑：检测到提取串味，已重提取 [{ext_target}]。")
                current_state_ccd[ext_target] = extracted_value
                print(f"[*] 策略大脑：成功抽取信息 [{ext_target}] -> {str(extracted_value)[:20]}...")

        # 硬兜底：防止阶段死锁
        if (
            timeout_advance_enabled
            and strategy_data.get("is_completed") != True
            and stage_turn_round >= max_turns_per_stage
        ):
            strategy_data["is_completed"] = True
            strategy_data["completion_override"] = "stage_timeout_advance"
            print(f"[*] 策略大脑：阶段达到最大轮次({max_turns_per_stage})，自动推进以避免死锁。")

        # 非空守卫：除 expected_extractions="无" 外，is_completed=true 时必须保证目标字段非空
        if ext_target and ext_target != "无" and strategy_data.get("is_completed") == True:
            completed_value = strategy_data.get(ext_target)
            completed_text = completed_value.strip() if isinstance(completed_value, str) else ""
            if not completed_text:
                repaired = retry_targeted_extraction(
                    ext_target=ext_target,
                    stage_name=current_stage_info.get("name", ""),
                    stage_instruction=stage_instruction_rendered,
                    therapist_text=therapist_text,
                    client_text=client_parsed.get("res", ""),
                    current_state_ccd=current_state_ccd
                )
                if repaired:
                    strategy_data[ext_target] = repaired
                    current_state_ccd[ext_target] = repaired
                    strategy_data["extraction_repaired"] = True
                    print(f"[*] 策略大脑：完成态空抽取已修复 [{ext_target}]。")
                else:
                    fallback = current_state_ccd.get(ext_target, "")
                    fallback_text = fallback.strip() if isinstance(fallback, str) else ""
                    final_value = fallback_text if fallback_text else "未明确提及"
                    strategy_data[ext_target] = final_value
                    current_state_ccd[ext_target] = final_value
                    strategy_data["extraction_fallback"] = "non_empty_guard"
                    print(f"[*] 策略大脑：完成态空抽取兜底填充 [{ext_target}] -> {final_value}")

        if strategy_data.get("is_completed") == True:
            print("[*] 策略大脑：当前阶段完成，推进游标。")
            strategy_completed_this_turn = True
            advanced_from_stage_name = current_stage_info.get("name", "")
            advanced_from_stage_index_1based = current_step_index + 1
            next_is_terminal_end = (
                current_step_index + 1 < len(session_playbook)
                and "本次会谈结束" in session_playbook[current_step_index + 1].get("name", "")
            )
            if next_is_terminal_end:
                if turn_log_enabled and turn_log_path:
                    append_jsonl(turn_log_path, {
                        "ts_utc": utc_ts(),
                        "run_id": output_paths.get("run_id", ""),
                        "client_id": client_id,
                        "session_num": session_num,
                        "turn_num": turn_count,
                        "stage_turn_round": stage_turn_round,
                        "stage_index_1based": current_step_index + 1,
                        "stage_name": current_stage_info.get("name", ""),
                        "phase": phase,
                        "therapist_text": therapist_text,
                        "client_text": client_parsed.get("res", ""),
                        "client_emo": client_parsed.get("emo", ""),
                        "client_act": client_parsed.get("act", ""),
                        "incongruence": inc_decision,
                        "strategy": strategy_data,
                        "tool_candidates": available_tools_filtered,
                        "tool_decision": tool_data,
                        "reference_homework": reference_homework,
                        "homework_candidates": homework_candidates,
                        "active_tool_before": active_tool_before,
                        "active_tool_after": active_tool_before,
                        "latest_state_ccd": current_state_ccd,
                        "event": "strategy_completed_before_terminal_end",
                    })
                if train_base_enabled and train_base_path:
                    rich_row = {
                        "ts_utc": utc_ts(),
                        "run_id": output_paths.get("run_id", ""),
                        "client_id": client_id,
                        "session_num": session_num,
                        "turn_num": turn_count,
                        "stage_turn_round": stage_turn_round,
                        "stage_index_1based": current_step_index + 1,
                        "stage_name": current_stage_info.get("name", ""),
                        "event": "strategy_completed_before_terminal_end",
                        "state_before": state_before_turn,
                        "state_after": dict(current_state_ccd),
                        "therapist": {"prompt": therapist_p, "raw_output": therapist_raw, "text": therapist_text},
                        "client": {
                            "prompt": client_p,
                            "raw_output": client_raw,
                            "text": client_parsed.get("res", ""),
                            "emo": client_parsed.get("emo", ""),
                            "act": client_parsed.get("act", ""),
                            "incongruence": inc_decision,
                        },
                        "strategy": {
                            "prompt": strategy_p,
                            "raw_output": strategy_res,
                            "parsed": strategy_data,
                            "expected_extractions": ext_target,
                        },
                        "tool": {
                            "llm_called": tool_llm_called,
                            "prompt": tool_p,
                            "raw_output": tool_res,
                            "parsed": tool_data,
                            "candidates": available_tools_filtered,
                            "active_tool_before": active_tool_before,
                            "active_tool_after": active_tool_before,
                        },
                        "homework": {
                            "reference_homework": reference_homework,
                            "candidates": homework_candidates,
                            "prompt": homework_prompt,
                            "raw_output": homework_raw,
                            "parsed": homework_parsed,
                        },
                    }
                    if train_base_enabled and train_base_path:
                        append_jsonl(train_base_path, rich_row)
                print("[*] 下一阶段为“本次会谈结束”，按规则直接收束会话。")
                current_step_index = len(session_playbook)
                break

            current_step_index += 1
            if current_step_index >= len(session_playbook):
                break
            current_stage_info = session_playbook[current_step_index]
            stage_instruction_rendered = render_stage_instruction(
                raw_instruction=current_stage_info.get("therapist_instruction", ""),
                continuity_state=continuity_state,
                current_state_ccd=current_state_ccd,
                extra_context={}
            )
            stage_step = current_stage_info.get("step_id", current_step_index + 1)
            try:
                stage_step = int(stage_step)
            except (TypeError, ValueError):
                stage_step = current_step_index + 1
            phase = get_phase_for_stage_step(session_num, stage_step, incongruence_cfg.get("phase_constraints", {}))

        # ==========================================
        # 4. Tool Controller RAG 检索与调度
        # ==========================================
        # 第一轮固定不用工具，避免会谈开场阶段过早触发
        if turn_count == 1:
            print("[*] 工具手：首轮跳过工具调用。")
            if turn_log_enabled and turn_log_path:
                append_jsonl(turn_log_path, {
                    "ts_utc": utc_ts(),
                    "run_id": output_paths.get("run_id", ""),
                    "client_id": client_id,
                    "session_num": session_num,
                    "turn_num": turn_count,
                    "stage_turn_round": stage_turn_round,
                    "stage_index_1based": current_step_index + 1,
                    "stage_name": current_stage_info.get("name", ""),
                    "phase": phase,
                    "therapist_text": therapist_text,
                    "client_text": client_parsed.get("res", ""),
                    "client_emo": client_parsed.get("emo", ""),
                    "client_act": client_parsed.get("act", ""),
                    "incongruence": inc_decision,
                    "strategy": strategy_data,
                    "tool_candidates": available_tools_filtered,
                    "tool_decision": tool_data,
                    "reference_homework": reference_homework,
                    "homework_candidates": homework_candidates,
                    "active_tool_before": active_tool_before,
                    "active_tool_after": active_tool_before,
                    "latest_state_ccd": current_state_ccd,
                    "event": "strategy_completed_advance" if strategy_completed_this_turn else "first_turn_skip_tool",
                    "advanced_from_stage_name": advanced_from_stage_name if strategy_completed_this_turn else "",
                    "advanced_from_stage_index_1based": advanced_from_stage_index_1based,
                })
            if train_base_enabled and train_base_path:
                rich_row = {
                    "ts_utc": utc_ts(),
                    "run_id": output_paths.get("run_id", ""),
                    "client_id": client_id,
                    "session_num": session_num,
                    "turn_num": turn_count,
                    "stage_turn_round": stage_turn_round,
                    "stage_index_1based": current_step_index + 1,
                    "stage_name": current_stage_info.get("name", ""),
                    "event": "strategy_completed_advance" if strategy_completed_this_turn else "first_turn_skip_tool",
                    "advanced_from_stage_name": advanced_from_stage_name if strategy_completed_this_turn else "",
                    "advanced_from_stage_index_1based": advanced_from_stage_index_1based,
                    "state_before": state_before_turn,
                    "state_after": dict(current_state_ccd),
                    "therapist": {"prompt": therapist_p, "raw_output": therapist_raw, "text": therapist_text},
                    "client": {
                        "prompt": client_p,
                        "raw_output": client_raw,
                        "text": client_parsed.get("res", ""),
                        "emo": client_parsed.get("emo", ""),
                        "act": client_parsed.get("act", ""),
                        "incongruence": inc_decision,
                    },
                    "strategy": {
                        "prompt": strategy_p,
                        "raw_output": strategy_res,
                        "parsed": strategy_data,
                        "expected_extractions": ext_target,
                    },
                    "tool": {
                        "llm_called": False,
                        "prompt": "",
                        "raw_output": "",
                        "parsed": tool_data,
                        "candidates": available_tools_filtered,
                        "active_tool_before": active_tool_before,
                        "active_tool_after": active_tool_before,
                    },
                    "homework": {
                        "reference_homework": reference_homework,
                        "candidates": homework_candidates,
                        "prompt": homework_prompt,
                        "raw_output": homework_raw,
                        "parsed": homework_parsed,
                    },
                }
                if train_base_enabled and train_base_path:
                    append_jsonl(train_base_path, rich_row)
            continue

        available_tools_filtered = retrieve_available_tools_rag(
            current_stage_name=current_stage_info['name'],
            tool_library=tool_library,
            current_stage_instruction=stage_instruction_rendered,
            latest_client_reply=client_parsed.get("res", ""),
            session_num=session_num,
            step_num=current_step_index + 1,
            tool_selection_cfg=tool_selection_cfg
        )
        candidate_id_map = {}
        for c in available_tools_filtered:
            cid = str(c.get("id", "")).strip()
            if cid:
                candidate_id_map[cid] = cid
                if cid.isdigit():
                    candidate_id_map[str(int(cid))] = cid

        # 无候选 + 无挂载工具时，直接 none，防止模型凭空触发
        if not available_tools_filtered and active_tool_full_obj is None:
            tool_data = {"tool_action": "none", "tool": "null", "guard_reason": "empty_candidates_skip_llm"}
        else:
            is_trigger_mode = active_tool_full_obj is None
            if is_trigger_mode:
                tool_template = prompts.get("tool_prompt_trigger") or prompts.get("tool_prompt", "")
            else:
                tool_template = prompts.get("tool_prompt_over") or prompts.get("tool_prompt", "")

            available_tools_for_prompt = str(available_tools_filtered) if available_tools_filtered else "空"
            if not is_trigger_mode:
                available_tools_for_prompt = "null"

            active_tool_for_prompt = "null"
            if active_tool_full_obj is not None:
                active_tool_for_prompt = (
                    f"工具描述: {active_tool_full_obj.get('content_description', '')}\n"
                    f"治疗师指引: {active_tool_full_obj.get('therapist_instructions', '')}\n"
                    # f"使用示例: {active_tool_full_obj.get('usage_example', '')}"
                ).strip()

            tool_p = tool_template.format(
                current_stage=current_stage_info['name'],
                expected_next_stage=expected_next_stage_name,
                active_tool=active_tool_for_prompt,
                available_tools=available_tools_for_prompt,
                dialogue=formatted_history
            )
            tool_llm_called = True
            tool_res = call_llm(tool_p, agent_name="tool")
            tool_data = parse_json_safe(tool_res)

            # 标准化 tool_action
            action = str(tool_data.get("tool_action", "none")).strip().lower()
            allowed_actions = {"trigger", "none"} if is_trigger_mode else {"over", "none"}
            if action not in allowed_actions:
                action = "none"
                tool_data["guard_reason"] = "invalid_tool_action"
            tool_data["tool_action"] = action

            # trigger 强校验：必须命中候选 ID
            if action == "trigger":
                requested_tool = str(tool_data.get("tool", "")).strip()
                canonical_tool = candidate_id_map.get(requested_tool)
                if not canonical_tool:
                    tool_data = {
                        "tool_action": "none",
                        "tool": "null",
                        "guard_reason": f"invalid_trigger_tool:{requested_tool or 'empty'}"
                    }
                else:
                    tool_data["tool"] = canonical_tool

            # 硬阈值：工具连续挂载过久时，强制结束，避免“挂载不下线”
            if (
                active_tool_full_obj is not None
                and tool_data.get("tool_action") == "none"
                and active_tool_age + 1 >= max_tool_turns
            ):
                tool_data["tool_action"] = "over"
                tool_data["tool"] = "null"
                tool_data["guard_reason"] = "force_over_max_tool_turns"
                tool_data["force_over"] = True

        if tool_data.get("tool_action") == "trigger":
            triggered_ok = False
            for t in tool_library:
                if str(t.get("tool_id", "")) == str(tool_data.get("tool")):
                    active_tool_full_obj = t
                    active_tool_age = 0
                    print(f"[*] 工具手：挂载工具 -> {t['tool_id']}")
                    triggered_ok = True
                    break
            if not triggered_ok:
                # 双重防护：即便通过上游校验，若库中仍未命中，回退 none
                tool_data = {"tool_action": "none", "tool": "null", "guard_reason": "tool_not_found_in_library"}
        elif tool_data.get("tool_action") == "over":
            print("[*] 工具手：卸载工具。")
            active_tool_full_obj = None
            active_tool_age = 0
        elif tool_data.get("tool_action") == "none":
            if active_tool_full_obj is not None:
                active_tool_age += 1
            else:
                active_tool_age = 0

        next_stage_extra_context = {}
        next_reference_homework = ""
        next_homework_candidates = []
        raw_next_stage_instruction = current_stage_info.get("therapist_instruction", "")
        if "{reference_homework}" in str(raw_next_stage_instruction):
            latest_client_reply = get_latest_client_reply(dialogue_history)
            (
                next_reference_homework,
                next_homework_candidates,
                next_homework_prompt,
                next_homework_raw,
                next_homework_parsed,
            ) = build_reference_homework(
                current_state_ccd=current_state_ccd,
                latest_client_reply=latest_client_reply,
                prompts=prompts,
                homework_selection_cfg=homework_selection_cfg
            )
            next_stage_extra_context["reference_homework"] = next_reference_homework
        else:
            next_homework_prompt = ""
            next_homework_raw = ""
            next_homework_parsed = {}
        pending_stage_index = current_step_index
        pending_stage_extra_context = next_stage_extra_context
        pending_reference_homework = next_reference_homework
        pending_homework_candidates = next_homework_candidates
        pending_homework_prompt = next_homework_prompt
        pending_homework_raw = next_homework_raw
        pending_homework_parsed = dict(next_homework_parsed) if isinstance(next_homework_parsed, dict) else {}

        if turn_log_enabled and turn_log_path:
            append_jsonl(turn_log_path, {
                "ts_utc": utc_ts(),
                "run_id": output_paths.get("run_id", ""),
                "client_id": client_id,
                "session_num": session_num,
                "turn_num": turn_count,
                "stage_turn_round": stage_turn_round,
                "stage_index_1based": current_step_index + 1,
                "stage_name": current_stage_info.get("name", ""),
                "phase": phase,
                "therapist_text": therapist_text,
                "client_text": client_parsed.get("res", ""),
                "client_emo": client_parsed.get("emo", ""),
                "client_act": client_parsed.get("act", ""),
                "incongruence": inc_decision,
                "strategy": strategy_data,
                "tool_candidates": available_tools_filtered,
                "tool_decision": tool_data,
                "reference_homework": reference_homework,
                "homework_candidates": homework_candidates,
                "next_reference_homework": next_reference_homework,
                "next_homework_candidates": next_homework_candidates,
                "active_tool_before": active_tool_before,
                "active_tool_after": active_tool_full_obj['tool_id'] if active_tool_full_obj else None,
                "latest_state_ccd": current_state_ccd,
                    "event": "strategy_completed_advance" if strategy_completed_this_turn else "normal_turn_end",
                    "advanced_from_stage_name": advanced_from_stage_name if strategy_completed_this_turn else "",
                    "advanced_from_stage_index_1based": advanced_from_stage_index_1based,
                })
        if train_base_enabled and train_base_path:
            rich_row = {
                "ts_utc": utc_ts(),
                "run_id": output_paths.get("run_id", ""),
                "client_id": client_id,
                "session_num": session_num,
                "turn_num": turn_count,
                "stage_turn_round": stage_turn_round,
                "stage_index_1based": current_step_index + 1,
                "stage_name": current_stage_info.get("name", ""),
                "event": "strategy_completed_advance" if strategy_completed_this_turn else "normal_turn_end",
                "advanced_from_stage_name": advanced_from_stage_name if strategy_completed_this_turn else "",
                "advanced_from_stage_index_1based": advanced_from_stage_index_1based,
                "state_before": state_before_turn,
                "state_after": dict(current_state_ccd),
                "therapist": {"prompt": therapist_p, "raw_output": therapist_raw, "text": therapist_text},
                "client": {
                    "prompt": client_p,
                    "raw_output": client_raw,
                    "text": client_parsed.get("res", ""),
                    "emo": client_parsed.get("emo", ""),
                    "act": client_parsed.get("act", ""),
                    "incongruence": inc_decision,
                },
                "strategy": {
                    "prompt": strategy_p,
                    "raw_output": strategy_res,
                    "parsed": strategy_data,
                    "expected_extractions": ext_target,
                },
                "tool": {
                    "llm_called": tool_llm_called,
                    "prompt": tool_p,
                    "raw_output": tool_res,
                    "parsed": tool_data,
                    "candidates": available_tools_filtered,
                    "active_tool_before": active_tool_before,
                    "active_tool_after": active_tool_full_obj['tool_id'] if active_tool_full_obj else None,
                },
                "homework": {
                    "reference_homework": reference_homework,
                    "candidates": homework_candidates,
                    "prompt": homework_prompt,
                    "raw_output": homework_raw,
                    "parsed": homework_parsed,
                    "next_reference_homework": next_reference_homework,
                    "next_candidates": next_homework_candidates,
                    "next_prompt": next_homework_prompt,
                    "next_raw_output": next_homework_raw,
                    "next_parsed": next_homework_parsed,
                },
            }
            if train_base_enabled and train_base_path:
                append_jsonl(train_base_path, rich_row)

    print(f"=== Client {client_id} 会话结束 ===\n")
    return {
        "run_id": output_paths.get("run_id", ""),
        "client_id": client_id,
        "session_num": session_num,
        "turn_log_path": turn_log_path if turn_log_enabled else "",
        "total_turns": turn_count,
        "completed_all_stages": current_step_index >= len(session_playbook),
        "last_stage_index_1based": min(current_step_index + 1, len(session_playbook)),
        "final_active_tool": active_tool_full_obj['tool_id'] if active_tool_full_obj else None,
        "final_state_ccd": current_state_ccd,
        "dialogue_history": dialogue_history,
        "datasets_compair": datasets_compair_rows,
    }

def main():
    parser = argparse.ArgumentParser(description="CBT 多智能体仿真系统")
    parser.add_argument(
        "--config",
        type=str,
        default=CONFIG_YAML_PATH,
        help="配置文件路径（默认 framework/multimodal/config.yaml）",
    )
    args = parser.parse_args()
    config_path = os.path.abspath(args.config)

    print("=== CBT 多智能体仿真系统启动 ===")
    
    # 1. 加载 config.yaml 超参数
    os.chdir(os.path.dirname(os.path.dirname(BASE_DIR)))
    config = load_config(config_path)
    setup_llm_from_config(config)
    init_pic_retrieval_from_config(config)
    hyperparams = config.get("hyperparameters", {})
    start_idx = hyperparams.get("start_client_index", 0)
    end_idx = hyperparams.get("end_client_index", 5)
    session_nums = parse_session_sequence(hyperparams.get("current_session", 1))
    cross_session_memory_enabled = bool(hyperparams.get("cross_session_memory_enabled", True))
    stage_flow_cfg = {
        "max_total_turns": hyperparams.get("max_total_turns", 30),
        "max_turns_per_stage": hyperparams.get("max_turns_per_stage", 3),
        "max_tool_turns": hyperparams.get("max_tool_turns", 4),
        "timeout_advance_enabled": hyperparams.get("timeout_advance_enabled", True),
        "history_window_messages": hyperparams.get("history_window_messages", 0),
    }
    incongruence_cfg = {
        "enabled": hyperparams.get("incongruence_enabled", False),
        "p_early": hyperparams.get("incongruence_p_early", 0.10),
        "p_mid": hyperparams.get("incongruence_p_mid", 0.30),
        "p_late": hyperparams.get("incongruence_p_late", 0.18),
        "act_dedup_window": int(hyperparams.get("incongruence_act_dedup_window", 6)),
        "emo_sampling_weights": hyperparams.get("incongruence_emo_sampling_weights", {}),
        "phase_constraints": config.get("stage_constraints", {}),
    }
    tool_selection_cfg = config.get("tool_selection", {})
    homework_selection_cfg = config.get("homework_selection", {})
    
    # 根据 config 提取设定的来访者阻抗风格
    style_ids = get_style_ids_from_config(config)
    
    print(f"[*] 超参数加载完毕:")
    print(f"    - 执行患者范围: {start_idx} 到 {end_idx - 1}")
    print(f"    - 当前 Session 序列: {session_nums}")
    print(f"    - 设定的沟通风格编号列表: {style_ids}")
    print(f"    - 跨Session记忆注入: {'开启' if cross_session_memory_enabled else '关闭(仅同Session记忆)'}")
    print(f"    - 会谈总轮次上限: {stage_flow_cfg.get('max_total_turns')}")
    print(f"    - 阶段最大轮次: {stage_flow_cfg.get('max_turns_per_stage')}")
    print(f"    - 工具最大挂载轮次: {stage_flow_cfg.get('max_tool_turns')}")
    print(f"    - 阶段超时推进: {'开启' if stage_flow_cfg.get('timeout_advance_enabled') else '关闭'}")
    print(f"    - 对话历史窗口(message条数): {stage_flow_cfg.get('history_window_messages')}")
    print(f"    - 不一致信号: {'开启' if incongruence_cfg['enabled'] else '关闭'}")
    if incongruence_cfg["enabled"]:
        print(f"    - 不一致动作去重窗口: {incongruence_cfg.get('act_dedup_window', 6)}")
    print(f"    - 工具筛选白名单: {'开启' if tool_selection_cfg.get('whitelist_enabled', False) else '关闭'}")
    print(f"    - Homework RAG: {'开启' if homework_selection_cfg.get('enabled', False) else '关闭'}")

    # 2. 动态加载所有外置物料
    paths_cfg = config.get("paths", {}) if isinstance(config, dict) else {}
    prompt_dir = paths_cfg.get("prompt_dir", "framework/prompts")
    clients_json_path = paths_cfg.get("clients_json", "data/Client_Case/clients_profile.json")
    tool_dir_path = paths_cfg.get("tool_dir", "data/Toollib")
    prompts = load_prompts(prompt_dir)
    ALL_CLIENTS = load_all_clients(clients_json_path)
    TOOL_LIBRARY = load_tool_library(tool_dir_path)

    # 3. 边界保护与批量执行
    total_clients = len(ALL_CLIENTS)
    actual_start = max(0, start_idx)
    actual_end = min(total_clients, end_idx)
    
    if actual_start >= actual_end:
        print("[警告] 起始索引大于或等于结束索引，无需执行。")
        return

    style_list = config.get("style_list", [])
    for selected_style_id in style_ids:
        if isinstance(style_list, list) and 0 <= selected_style_id < len(style_list):
            selected_style = style_list[selected_style_id]
        else:
            selected_style = "默认沟通风格"

        print(f"\n=== 开始生成 Style {selected_style_id} ===")
        print(f"    - 当前沟通风格: {selected_style}")

        for session_num in session_nums:
            print(f"\n=== 开始生成 Session {session_num} ===")
            output_paths = build_output_paths(config, session_num)

            if output_paths.get("turn_log_enabled"):
                if output_paths.get("turn_log_path"):
                    print(f"    - 过程日志输出(固定): {output_paths.get('turn_log_path')}")
                else:
                    print(
                        "    - 过程日志输出(分文件): "
                        f"{output_paths.get('process_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.jsonl"
                    )
            if output_paths.get("dataset_save_enabled"):
                if output_paths.get("dataset_path"):
                    print(f"    - 会话数据集输出(固定): {output_paths.get('dataset_path')}")
                else:
                    print(
                        "    - 会话数据集输出(分文件): "
                        f"{output_paths.get('dataset_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.json"
                    )
            if output_paths.get("datasets_compair_enabled"):
                if output_paths.get("datasets_compair_path"):
                    print(f"    - 对比数据集输出(固定): {output_paths.get('datasets_compair_path')}")
                else:
                    print(
                        "    - 对比数据集输出(分文件): "
                        f"{output_paths.get('datasets_compair_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.json"
                    )
            if output_paths.get("train_base_enabled"):
                if output_paths.get("train_base_path"):
                    print(f"    - 训练Base输出(固定): {output_paths.get('train_base_path')}")
                else:
                    print(
                        "    - 训练Base输出(分文件): "
                        f"{output_paths.get('train_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.jsonl"
                    )
            if output_paths.get("dataset_save_enabled"):
                if output_paths.get("summary_path"):
                    print(f"    - 汇总输出(固定): {output_paths.get('summary_path')}")
                else:
                    print(
                        "    - 汇总输出(分文件): "
                        f"{output_paths.get('summary_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.jsonl"
                    )
            if output_paths.get("continuity_path"):
                print(f"    - 跨Session状态输出(固定): {output_paths.get('continuity_path')}")
            else:
                print(
                    "    - 跨Session状态输出(分文件): "
                    f"{output_paths.get('continuity_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.jsonl"
                )

            session_prefix = f"session{session_num}"
            SESSION_PLAYBOOK = build_session_playbook(prompts, session_prefix=session_prefix)
            if not SESSION_PLAYBOOK:
                print(f"[错误] 无法从 prompt 目录中解析出 {session_prefix} 的剧本，请检查键名！")
                continue

            precompute_tool_and_stage_embeddings(
                tool_library=TOOL_LIBRARY,
                session_playbook=SESSION_PLAYBOOK,
                tool_selection_cfg=tool_selection_cfg
            )
            precompute_homework_embeddings(homework_selection_cfg=homework_selection_cfg)

            if output_paths.get("turn_log_enabled") and output_paths.get("turn_log_path"):
                ensure_parent_dir(output_paths["turn_log_path"])
                with open(output_paths["turn_log_path"], "w", encoding="utf-8"):
                    pass
            if output_paths.get("train_base_enabled") and output_paths.get("train_base_path"):
                ensure_parent_dir(output_paths["train_base_path"])
                with open(output_paths["train_base_path"], "w", encoding="utf-8"):
                    pass
            if output_paths.get("dataset_save_enabled") and output_paths.get("dataset_path"):
                ensure_parent_dir(output_paths["dataset_path"])
                write_json(output_paths["dataset_path"], [])
            if output_paths.get("datasets_compair_enabled") and output_paths.get("datasets_compair_path"):
                ensure_parent_dir(output_paths["datasets_compair_path"])
                write_json(output_paths["datasets_compair_path"], [])
            if output_paths.get("dataset_save_enabled") and output_paths.get("summary_path"):
                ensure_parent_dir(output_paths["summary_path"])
                with open(output_paths["summary_path"], "w", encoding="utf-8"):
                    pass

            all_session_records = []
            fixed_dataset_records = []
            fixed_compair_records = []

            for i in range(actual_start, actual_end):
                client_profile = normalize_client_profile(ALL_CLIENTS[i])
                client_key = str(client_profile.get("id", "Unknown_Client"))
                client_output_paths = dict(output_paths)

                client_dataset_path = output_paths.get("dataset_path")
                client_datasets_compair_path = output_paths.get("datasets_compair_path")
                client_summary_path = output_paths.get("summary_path")
                client_continuity_path = output_paths.get("continuity_path")
                prev_continuity_path = output_paths.get("continuity_path")

                if output_paths.get("turn_log_enabled") and not output_paths.get("turn_log_path"):
                    client_turn_log_path = build_client_turn_log_path(
                        config=config,
                        style_id=selected_style_id,
                        client_id=client_key,
                        session_num=session_num
                    )
                    client_output_paths["turn_log_path"] = client_turn_log_path
                    ensure_parent_dir(client_turn_log_path)
                    with open(client_turn_log_path, "w", encoding="utf-8"):
                        pass
                if output_paths.get("train_base_enabled") and not output_paths.get("train_base_path"):
                    client_train_base_path = build_client_train_base_path(
                        config=config,
                        style_id=selected_style_id,
                        client_id=client_key,
                        session_num=session_num
                    )
                    client_output_paths["train_base_path"] = client_train_base_path
                    ensure_parent_dir(client_train_base_path)
                    with open(client_train_base_path, "w", encoding="utf-8"):
                        pass
                if output_paths.get("dataset_save_enabled") and not output_paths.get("dataset_path"):
                    client_dataset_path = build_client_dataset_path(
                        config=config,
                        style_id=selected_style_id,
                        client_id=client_key,
                        session_num=session_num
                    )
                if output_paths.get("datasets_compair_enabled") and not output_paths.get("datasets_compair_path"):
                    client_datasets_compair_path = build_client_dataset_compair_path(
                        config=config,
                        style_id=selected_style_id,
                        client_id=client_key,
                        session_num=session_num
                    )
                if output_paths.get("dataset_save_enabled") and not output_paths.get("summary_path"):
                    client_summary_path = build_client_summary_path(
                        config=config,
                        style_id=selected_style_id,
                        client_id=client_key,
                        session_num=session_num
                    )
                    ensure_parent_dir(client_summary_path)
                    with open(client_summary_path, "w", encoding="utf-8"):
                        pass
                if not output_paths.get("continuity_path"):
                    client_continuity_path = build_client_continuity_path(
                        config=config,
                        style_id=selected_style_id,
                        client_id=client_key,
                        session_num=session_num
                    )
                    if session_num > 1:
                        prev_continuity_path = build_client_continuity_path(
                            config=config,
                            style_id=selected_style_id,
                            client_id=client_key,
                            session_num=session_num - 1
                        )
                    else:
                        prev_continuity_path = ""

                client_output_paths["dataset_path"] = client_dataset_path
                client_output_paths["datasets_compair_path"] = client_datasets_compair_path
                client_output_paths["summary_path"] = client_summary_path
                client_output_paths["continuity_path"] = client_continuity_path

                prev_meta = load_continuity_state(prev_continuity_path)
                continuity_state = {}
                if cross_session_memory_enabled and session_num > 1:
                    continuity_state = extract_prev_state_from_continuity(
                        meta_obj=prev_meta,
                        client_key=client_key,
                        expected_prev_session=session_num - 1,
                        style_id=selected_style_id
                    )
                continuity_state_scoped = build_session_continuity_state(SESSION_PLAYBOOK, continuity_state)

                session_record = run_single_session(
                    client_profile=client_profile,
                    session_playbook=SESSION_PLAYBOOK,
                    prompts=prompts,
                    tool_library=TOOL_LIBRARY,
                    selected_style=selected_style,
                    selected_style_id=selected_style_id,
                    session_num=session_num,
                    incongruence_cfg=incongruence_cfg,
                    tool_selection_cfg=tool_selection_cfg,
                    homework_selection_cfg=homework_selection_cfg,
                    stage_flow_cfg=stage_flow_cfg,
                    output_paths=client_output_paths,
                    continuity_state=continuity_state_scoped
                )
                all_session_records.append(session_record)
                dataset_record = to_training_dataset_record(session_record)
                if output_paths.get("dataset_save_enabled") and client_dataset_path:
                    if output_paths.get("dataset_path"):
                        fixed_dataset_records.append(dataset_record)
                        write_json(client_dataset_path, fixed_dataset_records)
                    else:
                        write_json(client_dataset_path, dataset_record)
                compair_record = session_record.get("datasets_compair", [])
                if output_paths.get("datasets_compair_enabled") and client_datasets_compair_path:
                    if output_paths.get("datasets_compair_path"):
                        fixed_compair_records.append(compair_record)
                        write_json(client_datasets_compair_path, fixed_compair_records)
                    else:
                        write_json(client_datasets_compair_path, compair_record)

                continuity_row = {
                    "ts_utc": utc_ts(),
                    "run_id": output_paths.get("run_id", ""),
                    "style_id": selected_style_id,
                    "client_id": client_key,
                    "session_num": session_num,
                    "latest_session": session_num,
                    "state": session_record.get("final_state_ccd", {}),
                    "updated_at_utc": utc_ts()
                }
                save_continuity_state(client_continuity_path, continuity_row)

                if output_paths.get("dataset_save_enabled"):
                    summary_row = {
                        "ts_utc": utc_ts(),
                        "run_id": output_paths.get("run_id", ""),
                        "style_id": selected_style_id,
                        "client_id": client_key,
                        "session_num": session_num,
                        "generated_at_utc": utc_ts(),
                        "total_turns": session_record.get("total_turns", 0),
                        "completed_all_stages": session_record.get("completed_all_stages", False),
                        "last_stage_index_1based": session_record.get("last_stage_index_1based", 0),
                        "final_active_tool": session_record.get("final_active_tool"),
                        "dataset_path": client_dataset_path or "",
                        "datasets_compair_path": client_datasets_compair_path or "",
                        "turn_log_path": client_output_paths.get("turn_log_path", ""),
                        "train_base_path": client_output_paths.get("train_base_path", ""),
                        "continuity_path": client_continuity_path or "",
                        "turn_log_pattern": (
                            f"{output_paths.get('process_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.jsonl"
                            if not output_paths.get("turn_log_path")
                            else ""
                        ),
                        "dataset_pattern": (
                            f"{output_paths.get('dataset_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.json"
                            if not output_paths.get("dataset_path")
                            else ""
                        ),
                        "datasets_compair_pattern": (
                            f"{output_paths.get('datasets_compair_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.json"
                            if not output_paths.get("datasets_compair_path")
                            else ""
                        ),
                        "train_base_pattern": (
                            f"{output_paths.get('train_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.jsonl"
                            if not output_paths.get("train_base_path")
                            else ""
                        ),
                        "summary_pattern": (
                            f"{output_paths.get('summary_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.jsonl"
                            if not output_paths.get("summary_path")
                            else ""
                        ),
                        "continuity_pattern": (
                            f"{output_paths.get('continuity_base_dir')}/{{style_id}}/{{client_id}}/session{session_num}.jsonl"
                            if not output_paths.get("continuity_path")
                            else ""
                        ),
                    }
                    if client_summary_path:
                        append_jsonl(client_summary_path, summary_row)
                        print(f"[*] 汇总已写入: {client_summary_path}")
        
    print("=== 所有批量仿真任务执行完毕 ===")

if __name__ == "__main__":
    main()
