#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "data/DISFA/local/Videos_LeftCamera"
LABEL_DIR = ROOT / "data/DISFA/local/ActionUnit_Labels"
BASE_DIR = ROOT / "runs/disfa"
PIC_DIR = BASE_DIR / "pic"
RECORD_DIR = BASE_DIR / "record"
INDEX_DIR = BASE_DIR / "index"
CLIENT_PROFILE_CSV = BASE_DIR / "cbt_client_profiles.csv"

MIN_INTENSITY = 1
TOPK_PER_EMOTION = 20
MIN_FRAME_GAP = 30
SUBJECT_RANGE = range(1, 33)
AU_LIST = [1, 2, 4, 5, 6, 9, 10, 12, 15, 17, 20, 25, 26]
EMOTIONS = ["sadness", "anger", "disgust", "surprise", "happiness", "fear", "neutral"]

EMOTION_DESCRIPTIONS = {
    "sadness": "表现出悲伤或委屈的情绪状态。",
    "anger": "表现出愤怒、受挫或防御的心理状态。",
    "disgust": "表现出厌恶或轻蔑，可能对当前话题感到排斥。",
    "surprise": "表现出惊讶，反映出对信息的意外。",
    "happiness": "表现出愉悦、放松或积极的情感反馈。",
    "fear": "表现出恐惧或焦虑，反映出不安或心理压力。",
    "neutral": "保持中立，处于平静的倾听或思考状态。",
}

AU_DESCRIPTIONS = {
    1: "内侧眉毛上扬",
    2: "外侧眉毛上扬",
    4: "眉头下压/皱眉",
    5: "上眼睑提升/瞪眼",
    6: "脸颊提升/眼周收紧",
    9: "鼻子皱起",
    10: "上唇提升",
    12: "嘴角上扬",
    15: "嘴角下拉/撇嘴",
    17: "下巴紧绷/抬起",
    20: "嘴唇横向拉伸",
    25: "嘴唇微张",
    26: "下颌自然下落",
}

# 更贴近当前系统 patient_emotion_action 的结构化描述
AU_STRUCTURED_ACTIONS = {
    1: ("眉部", "内侧上扬"),
    2: ("眉部", "外侧上扬"),
    4: ("眉部", "下压/皱眉"),
    5: ("眼部", "睁大"),
    6: ("眼部", "收紧"),
    9: ("鼻部", "皱起"),
    10: ("嘴部", "上唇提升"),
    12: ("嘴部", "上扬"),
    15: ("嘴部", "下拉"),
    17: ("颌颚", "紧绷/抬起"),
    20: ("嘴部", "横向拉伸"),
    25: ("嘴部", "微张"),
    26: ("颌颚", "自然下落"),
}


def ensure_dirs() -> None:
    for path in [BASE_DIR, PIC_DIR, RECORD_DIR, INDEX_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def list_subjects(subjects_arg: str) -> List[str]:
    if not subjects_arg or subjects_arg.strip().lower() == "all":
        return [f"SN{str(i).zfill(3)}" for i in SUBJECT_RANGE]
    out = []
    for item in subjects_arg.split(","):
        s = item.strip()
        if not s:
            continue
        if re.fullmatch(r"SN\d{3}", s):
            out.append(s)
            continue
        if s.isdigit():
            out.append(f"SN{int(s):03d}")
    dedup = []
    seen = set()
    for s in out:
        if s not in seen:
            dedup.append(s)
            seen.add(s)
    return dedup


def get_emotions_and_scores(au: Dict[int, int]) -> List[Tuple[str, int]]:
    matched = []
    if all(au.get(a, 0) == 0 for a in AU_LIST):
        return [("neutral", 1)]

    if au.get(20, 0) >= MIN_INTENSITY:
        score = au.get(20, 0) * 2 + au.get(1, 0) + au.get(4, 0) + au.get(5, 0) - au.get(12, 0)
        matched.append(("fear", score))
    if au.get(9, 0) >= MIN_INTENSITY or au.get(10, 0) >= MIN_INTENSITY or au.get(17, 0) >= MIN_INTENSITY:
        score = au.get(9, 0) * 3 + au.get(10, 0) * 2 + au.get(17, 0) - au.get(12, 0)
        matched.append(("disgust", score))
    if au.get(15, 0) >= MIN_INTENSITY:
        score = au.get(15, 0) * 3 + au.get(4, 0) + au.get(1, 0) * 2 - au.get(12, 0) * 2
        matched.append(("sadness", score))
    if (au.get(1, 0) >= MIN_INTENSITY or au.get(2, 0) >= MIN_INTENSITY) and au.get(4, 0) == 0:
        score = au.get(1, 0) + au.get(2, 0) + au.get(5, 0) * 2 - au.get(9, 0)
        matched.append(("surprise", score))
    if au.get(12, 0) >= MIN_INTENSITY:
        score = au.get(12, 0) * 2 + au.get(6, 0) * 2 - au.get(4, 0)
        matched.append(("happiness", score))
    if au.get(4, 0) >= MIN_INTENSITY:
        score = au.get(4, 0) * 3 + au.get(5, 0) - au.get(15, 0) * 2 - au.get(1, 0) * 2
        matched.append(("anger", score))
    return matched


def compute_image_quality(frame) -> Tuple[float, float]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    return blur_score, brightness


def build_action_texts(au_values: Dict[int, int]) -> Tuple[str, str]:
    raw_parts = []
    grouped: Dict[str, List[str]] = {}
    for au_id in AU_LIST:
        intensity = int(au_values.get(au_id, 0) or 0)
        if intensity < MIN_INTENSITY:
            continue
        raw_parts.append(f"{AU_DESCRIPTIONS[au_id]}(强度{intensity})")
        region, action = AU_STRUCTURED_ACTIONS[au_id]
        grouped.setdefault(region, []).append(f"{action}(强度{intensity})")

    raw_text = "，".join(raw_parts) if raw_parts else "面部肌肉自然放松，无明显动作"
    if not grouped:
        structured = "自然放松"
    else:
        ordered = []
        for region in ["眉部", "眼部", "鼻部", "嘴部", "颌颚"]:
            vals = grouped.get(region)
            if vals:
                ordered.append(f"{region}=" + "、".join(vals))
        structured = ";".join(ordered)
    return raw_text, structured


def semantic_text_for_emotion(subject_id: str, emotion: str, score: int) -> str:
    intensity_prefix = "【强烈】" if score >= 6 else "【中等】" if score >= 3 else "【轻微】"
    if emotion == "neutral":
        intensity_prefix = ""
    return f"受试者 {subject_id} {intensity_prefix}{EMOTION_DESCRIPTIONS[emotion]}".strip()


def select_topk_with_min_gap(
    candidates: List[Tuple[int, int]],
    topk: int,
    min_frame_gap: int,
) -> List[Tuple[int, int]]:
    if not candidates:
        return []

    topk = max(1, int(topk))
    min_frame_gap = max(0, int(min_frame_gap))

    ranked = sorted(candidates, key=lambda x: (-x[1], x[0]))
    selected: List[Tuple[int, int]] = []

    for frame_idx, score in ranked:
        if len(selected) >= topk:
            break
        if min_frame_gap > 0:
            too_close = any(abs(frame_idx - kept_frame) < min_frame_gap for kept_frame, _ in selected)
            if too_close:
                continue
        selected.append((frame_idx, score))

    if len(selected) < topk:
        selected_frames = {frame_idx for frame_idx, _ in selected}
        for frame_idx, score in ranked:
            if len(selected) >= topk:
                break
            if frame_idx in selected_frames:
                continue
            selected.append((frame_idx, score))
            selected_frames.add(frame_idx)

    return sorted(selected, key=lambda x: x[0])


def relative_path(path: Path) -> str:
    return Path(os.path.relpath(path, ROOT)).as_posix()


def metadata_headers() -> List[str]:
    return [
        "Subject_ID",
        "Image_Name",
        "Emotion_Label",
        "Expression_Score",
        "Frame_Index",
        "File_Path",
        "Semantic_Description",
        "Physical_Action_Details",
        "Physical_Action_Structured",
        "Blur_Score",
        "Brightness",
        "Patient_Emotion_Action",
        "AU_JSON",
    ]


def load_au_data(subject_id: str) -> Tuple[Dict[int, Dict[int, int]], int]:
    label_root = LABEL_DIR / subject_id
    au_data: Dict[int, Dict[int, int]] = {}
    for au_id in AU_LIST:
        path = label_root / f"{subject_id}_au{au_id}.txt"
        if not path.exists():
            continue
        per_frame = {}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if "," not in line:
                    continue
                frame_idx, intensity = line.strip().split(",", 1)
                try:
                    per_frame[int(frame_idx)] = int(intensity)
                except ValueError:
                    continue
        au_data[au_id] = per_frame

    base_file = label_root / f"{subject_id}_au4.txt"
    if not base_file.exists():
        raise FileNotFoundError(f"缺少基准 AU 标签文件: {base_file}")
    with base_file.open("r", encoding="utf-8") as f:
        total_frames = sum(1 for _ in f)
    return au_data, total_frames


def process_single_subject(
    subject_id: str,
    topk_per_emotion: int = TOPK_PER_EMOTION,
    min_frame_gap: int = MIN_FRAME_GAP,
) -> Optional[Path]:
    video_path = VIDEO_DIR / f"LeftVideo{subject_id}_comp.avi"
    label_root = LABEL_DIR / subject_id
    output_base = PIC_DIR / subject_id
    csv_output = RECORD_DIR / f"{subject_id}_Metadata.csv"

    if not video_path.exists() or not label_root.exists():
        print(f"⚠️ 跳过 {subject_id}：视频或标签文件不存在。")
        return None

    print(f"\n========== 开始处理受试者: {subject_id} ==========")
    for emotion in EMOTIONS:
        (output_base / emotion).mkdir(parents=True, exist_ok=True)

    try:
        au_data, total_frames = load_au_data(subject_id)
    except Exception as exc:
        print(f"⚠️ 跳过 {subject_id}：{exc}")
        return None

    candidates = {emotion: [] for emotion in EMOTIONS}
    for frame_idx in range(1, total_frames + 1):
        current_au = {au_id: au_data.get(au_id, {}).get(frame_idx, 0) for au_id in AU_LIST}
        for emotion, score in get_emotions_and_scores(current_au):
            candidates[emotion].append((frame_idx, score))

    target_frames: Dict[int, List[Tuple[str, int]]] = {}
    stats = {}
    for emotion in EMOTIONS:
        frames = candidates[emotion]
        selected = select_topk_with_min_gap(
            candidates=frames,
            topk=topk_per_emotion,
            min_frame_gap=min_frame_gap,
        )
        stats[emotion] = len(selected)
        for frame_idx, score in selected:
            target_frames.setdefault(frame_idx, []).append((emotion, score))

    cap = cv2.VideoCapture(str(video_path))
    csv_rows = []
    for frame_idx in sorted(target_frames.keys()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx - 1)
        ret, frame = cap.read()
        if not ret:
            continue

        current_au = {au_id: au_data.get(au_id, {}).get(frame_idx, 0) for au_id in AU_LIST}
        raw_action_text, structured_action_text = build_action_texts(current_au)
        blur_score, brightness = compute_image_quality(frame)
        au_json = json.dumps(current_au, ensure_ascii=False, sort_keys=True)

        for emotion, score in target_frames[frame_idx]:
            img_name = f"{subject_id}_{emotion}_score{score}_f{frame_idx}.jpg"
            img_path = output_base / emotion / img_name
            cv2.imwrite(str(img_path), frame)
            semantic_text = semantic_text_for_emotion(subject_id, emotion, score)
            patient_emotion_action = f"情绪:{emotion}, 动作:{structured_action_text}"
            csv_rows.append({
                "Subject_ID": subject_id,
                "Image_Name": img_name,
                "Emotion_Label": emotion,
                "Expression_Score": score,
                "Frame_Index": frame_idx,
                "File_Path": relative_path(img_path),
                "Semantic_Description": semantic_text,
                "Physical_Action_Details": raw_action_text,
                "Physical_Action_Structured": structured_action_text,
                "Blur_Score": round(blur_score, 4),
                "Brightness": round(brightness, 4),
                "Patient_Emotion_Action": patient_emotion_action,
                "AU_JSON": au_json,
            })
    cap.release()

    with csv_output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=metadata_headers())
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"✅ {subject_id} 处理完成！")
    for emotion, count in stats.items():
        print(f"   - {emotion}: {count} 张")
    return csv_output


def sync_and_clean_dataset() -> None:
    print("🔍 正在同步图片库与记录文件...")
    csv_db = {}
    if RECORD_DIR.exists():
        for file in RECORD_DIR.iterdir():
            if file.name.endswith("_Metadata.csv"):
                with file.open("r", encoding="utf-8-sig") as f:
                    for row in csv.DictReader(f):
                        csv_db[row.get("Image_Name", "")] = row

    new_csv_data: Dict[str, List[Dict[str, str]]] = {}
    renamed_count = 0
    kept_count = 0

    for root, _, files in os.walk(PIC_DIR):
        root_path = Path(root)
        emotion = root_path.name
        subject_id = root_path.parent.name
        if emotion not in EMOTIONS:
            continue
        for filename in files:
            if not filename.lower().endswith(".jpg"):
                continue
            match = re.match(r"(SN\d+)_([a-zA-Z]+)_score(\d+)_f(\d+)\.jpg", filename)
            if not match:
                print(f"⚠️ 无法解析文件名格式: {filename}")
                continue
            _, _, score, frame_idx = match.groups()
            new_filename = f"{subject_id}_{emotion}_score{score}_f{frame_idx}.jpg"
            old_path = root_path / filename
            new_path = root_path / new_filename
            if new_filename != filename:
                os.rename(old_path, new_path)
                renamed_count += 1
            else:
                kept_count += 1

            old_row = csv_db.get(filename, {})
            semantic_text = semantic_text_for_emotion(subject_id, emotion, int(score))
            physical_details = old_row.get("Physical_Action_Details", "面部肌肉自然放松，无明显动作")
            structured_details = old_row.get("Physical_Action_Structured", "自然放松")
            blur_score = old_row.get("Blur_Score", "")
            brightness = old_row.get("Brightness", "")
            au_json = old_row.get("AU_JSON", "{}")
            patient_emotion_action = old_row.get("Patient_Emotion_Action", f"情绪:{emotion}, 动作:{structured_details}")

            row = {
                "Subject_ID": subject_id,
                "Image_Name": new_filename,
                "Emotion_Label": emotion,
                "Expression_Score": score,
                "Frame_Index": frame_idx,
                "File_Path": relative_path(new_path),
                "Semantic_Description": semantic_text,
                "Physical_Action_Details": physical_details,
                "Physical_Action_Structured": structured_details,
                "Blur_Score": blur_score,
                "Brightness": brightness,
                "Patient_Emotion_Action": patient_emotion_action,
                "AU_JSON": au_json,
            }
            new_csv_data.setdefault(subject_id, []).append(row)

    for subject_id, rows in new_csv_data.items():
        rows = sorted(rows, key=lambda x: int(x["Frame_Index"]))
        csv_output = RECORD_DIR / f"{subject_id}_Metadata.csv"
        with csv_output.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=metadata_headers())
            writer.writeheader()
            writer.writerows(rows)

    total_existing = renamed_count + kept_count
    deleted_count = max(0, len(csv_db) - total_existing)
    print("🎉 同步完成！")
    print(f"  - 保留且未改动: {kept_count}")
    print(f"  - 发现并重命名: {renamed_count}")
    print(f"  - 识别删除项: {deleted_count}")


def verify_dataset_integrity() -> int:
    print("🩺 正在校验图片库与记录文件一致性...")
    if not RECORD_DIR.exists():
        print(f"❌ 找不到记录目录: {RECORD_DIR}")
        return 1
    csv_files = sorted(RECORD_DIR.glob("*_Metadata.csv"))
    if not csv_files:
        print("⚠️ 没有找到任何 _Metadata.csv 文件。")
        return 1

    total_records = 0
    missing_images = []
    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                total_records += 1
                subject_id = row["Subject_ID"]
                emotion = row["Emotion_Label"]
                img_name = row["Image_Name"]
                expected_path = PIC_DIR / subject_id / emotion / img_name
                if not expected_path.exists():
                    missing_images.append({
                        "csv_file": csv_path.name,
                        "image_name": img_name,
                        "expected_path": str(expected_path),
                    })
    print(f"🔍 累计核对条目: {total_records}")
    if not missing_images:
        print("✅ 所有 CSV 条目均已通过验证。")
        return 0

    print(f"❌ 发现 {len(missing_images)} 个缺失项。")
    for item in missing_images[:10]:
        print(f"  - {item['image_name']} | {item['csv_file']} | {item['expected_path']}")
    return 1


def build_master_index() -> Tuple[Path, Path]:
    ensure_dirs()
    rows = []
    csv_files = sorted(RECORD_DIR.glob("*_Metadata.csv"))
    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                enriched = dict(row)
                rows.append(enriched)

    master_csv = INDEX_DIR / "pic_index.csv"
    master_jsonl = INDEX_DIR / "pic_index.jsonl"

    with master_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=(list(rows[0].keys()) if rows else ["Subject_ID"]))
        writer.writeheader()
        if rows:
            writer.writerows(rows)

    with master_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✅ 总索引已写入: {master_csv}")
    print(f"✅ JSONL 索引已写入: {master_jsonl}")
    return master_csv, master_jsonl


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def build_stats() -> Tuple[Path, Path]:
    ensure_dirs()
    csv_files = sorted(RECORD_DIR.glob("*_Metadata.csv"))
    if not csv_files:
        raise FileNotFoundError(f"未找到任何 Metadata.csv: {RECORD_DIR}")

    coverage_rows = []
    summary = {
        "subjects": 0,
        "images": 0,
        "empty_subject_emotions": {},
        "emotion_totals": {emotion: 0 for emotion in EMOTIONS},
    }

    for csv_path in csv_files:
        subject_id = csv_path.stem.replace("_Metadata", "")
        summary["subjects"] += 1
        by_emotion = {
            emotion: {
                "count": 0,
                "frame_min": None,
                "frame_max": None,
                "frame_values": [],
                "blur_sum": 0.0,
                "brightness_sum": 0.0,
            }
            for emotion in EMOTIONS
        }

        with csv_path.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                emotion = str(row.get("Emotion_Label", "") or "").strip()
                if emotion not in by_emotion:
                    continue
                frame_idx = _safe_int(row.get("Frame_Index", 0))
                blur = _safe_float(row.get("Blur_Score", 0.0))
                brightness = _safe_float(row.get("Brightness", 0.0))

                stats = by_emotion[emotion]
                stats["count"] += 1
                stats["blur_sum"] += blur
                stats["brightness_sum"] += brightness
                stats["frame_values"].append(frame_idx)
                stats["frame_min"] = frame_idx if stats["frame_min"] is None else min(stats["frame_min"], frame_idx)
                stats["frame_max"] = frame_idx if stats["frame_max"] is None else max(stats["frame_max"], frame_idx)

        empty_emotions = []
        for emotion in EMOTIONS:
            stats = by_emotion[emotion]
            count = int(stats["count"])
            summary["images"] += count
            summary["emotion_totals"][emotion] += count
            if count == 0:
                empty_emotions.append(emotion)
            frame_span = ""
            mean_frame_gap = ""
            if count > 0 and stats["frame_min"] is not None and stats["frame_max"] is not None:
                frame_span_val = int(stats["frame_max"]) - int(stats["frame_min"])
                frame_span = frame_span_val
                frame_values_sorted = sorted(stats["frame_values"])
                if len(frame_values_sorted) >= 2:
                    gaps = [
                        frame_values_sorted[i] - frame_values_sorted[i - 1]
                        for i in range(1, len(frame_values_sorted))
                    ]
                    mean_frame_gap = round(sum(gaps) / len(gaps), 2)

            coverage_rows.append({
                "Subject_ID": subject_id,
                "Emotion_Label": emotion,
                "Image_Count": count,
                "Frame_Min": "" if stats["frame_min"] is None else stats["frame_min"],
                "Frame_Max": "" if stats["frame_max"] is None else stats["frame_max"],
                "Frame_Span": frame_span,
                "Mean_Frame_Gap": mean_frame_gap,
                "Mean_Blur_Score": "" if count == 0 else round(stats["blur_sum"] / count, 4),
                "Mean_Brightness": "" if count == 0 else round(stats["brightness_sum"] / count, 4),
            })
        summary["empty_subject_emotions"][subject_id] = empty_emotions

    coverage_csv = INDEX_DIR / "emotion_coverage.csv"
    summary_json = INDEX_DIR / "emotion_coverage_summary.json"

    with coverage_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Subject_ID",
                "Emotion_Label",
                "Image_Count",
                "Frame_Min",
                "Frame_Max",
                "Frame_Span",
                "Mean_Frame_Gap",
                "Mean_Blur_Score",
                "Mean_Brightness",
            ],
        )
        writer.writeheader()
        writer.writerows(coverage_rows)

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("📊 图片库统计完成")
    print(f"  - subject 数: {summary['subjects']}")
    print(f"  - 图片总数: {summary['images']}")
    print("  - 各情绪总图数:")
    for emotion in EMOTIONS:
        print(f"    - {emotion}: {summary['emotion_totals'][emotion]}")

    sparse_subjects = [(k, v) for k, v in summary["empty_subject_emotions"].items() if v]
    if sparse_subjects:
        print("  - 存在空情绪分类的 subject（仅展示前 10 个）:")
        for subject_id, empty_emotions in sparse_subjects[:10]:
            print(f"    - {subject_id}: {empty_emotions}")

    print(f"✅ 覆盖统计已写入: {coverage_csv}")
    print(f"✅ 汇总统计已写入: {summary_json}")
    return coverage_csv, summary_json


def generate_client_profiles() -> None:
    try:
        from deepface import DeepFace
    except ImportError:
        print("⚠️ 未安装 deepface，跳过 client_profiles 生成。可执行: pip install deepface")
        return

    profiles = []
    subjects = sorted([p.name for p in PIC_DIR.iterdir() if p.is_dir() and p.name.startswith("SN")]) if PIC_DIR.exists() else []
    print(f"🕵️ 开始为 {len(subjects)} 位来访者构建基础画像...")

    for subject_id in subjects:
        subject_dir = PIC_DIR / subject_id
        target_img = None
        neutral_dir = subject_dir / "neutral"
        if neutral_dir.exists():
            imgs = sorted(neutral_dir.glob("*.jpg"))
            if imgs:
                target_img = imgs[0]
        if target_img is None:
            for emotion_dir in sorted(subject_dir.iterdir()):
                if emotion_dir.is_dir():
                    imgs = sorted(emotion_dir.glob("*.jpg"))
                    if imgs:
                        target_img = imgs[0]
                        break
        if target_img is None:
            print(f"⚠️ {subject_id} 缺少可用图片，跳过。")
            continue

        try:
            analysis = DeepFace.analyze(
                img_path=str(target_img),
                actions=["age", "gender"],
                enforce_detection=False,
            )
            result = analysis[0] if isinstance(analysis, list) else analysis
            gender_dict = result.get("gender", {})
            gender = "男" if gender_dict.get("Man", 0) > gender_dict.get("Woman", 0) else "女"
            age = result.get("age", "")
            profiles.append({"Subject_ID": subject_id, "Gender": gender, "Age": age})
            print(f"✅ {subject_id}: {gender}, 约 {age} 岁")
        except Exception as exc:
            print(f"❌ 分析 {subject_id} 时出错: {exc}")

    with CLIENT_PROFILE_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["Subject_ID", "Gender", "Age"])
        writer.writeheader()
        writer.writerows(profiles)
    print(f"✅ client_profiles 已写入: {CLIENT_PROFILE_CSV}")


def run_extract(subjects_arg: str, topk: int, min_frame_gap: int) -> None:
    ensure_dirs()
    subjects = list_subjects(subjects_arg)
    print(f"🚀 开始提取，共 {len(subjects)} 个受试者...")
    print(f"    - topk_per_emotion: {topk}")
    print(f"    - min_frame_gap: {min_frame_gap}")
    for subject_id in subjects:
        process_single_subject(
            subject_id,
            topk_per_emotion=topk,
            min_frame_gap=min_frame_gap,
        )
    print("🎉 图片提取完成。")


def run_all(subjects_arg: str, topk: int, min_frame_gap: int, with_profiles: bool) -> int:
    run_extract(subjects_arg, topk, min_frame_gap)
    sync_and_clean_dataset()
    build_master_index()
    verify_code = verify_dataset_integrity()
    if with_profiles:
        generate_client_profiles()
    return verify_code


def main() -> None:
    parser = argparse.ArgumentParser(description="构建适配当前 CBT 系统的图片库，输出到 runs/disfa")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_extract = subparsers.add_parser("extract", help="从 DISFA 视频和 AU 标签中提取图片")
    p_extract.add_argument("--subjects", default="all", help="如 all 或 SN001,SN002")
    p_extract.add_argument("--topk-per-emotion", type=int, default=TOPK_PER_EMOTION)
    p_extract.add_argument("--min-frame-gap", type=int, default=MIN_FRAME_GAP)

    p_sync = subparsers.add_parser("sync", help="同步图片库与每个 subject 的 Metadata.csv")
    p_verify = subparsers.add_parser("verify", help="校验图片与 CSV 一致性")
    p_index = subparsers.add_parser("build-index", help="生成总索引 CSV/JSONL")
    p_stats = subparsers.add_parser("stats", help="生成图片库覆盖统计与质量统计")
    p_profiles = subparsers.add_parser("profiles", help="生成 client_profiles.csv（依赖 deepface）")

    p_all = subparsers.add_parser("all", help="抽图 + 同步 + 建索引 + 校验")
    p_all.add_argument("--subjects", default="all", help="如 all 或 SN001,SN002")
    p_all.add_argument("--topk-per-emotion", type=int, default=TOPK_PER_EMOTION)
    p_all.add_argument("--min-frame-gap", type=int, default=MIN_FRAME_GAP)
    p_all.add_argument("--with-profiles", action="store_true", help="顺带生成 client_profiles.csv")

    args = parser.parse_args()
    if args.command == "extract":
        run_extract(args.subjects, args.topk_per_emotion, args.min_frame_gap)
    elif args.command == "sync":
        ensure_dirs()
        sync_and_clean_dataset()
    elif args.command == "verify":
        ensure_dirs()
        raise SystemExit(verify_dataset_integrity())
    elif args.command == "build-index":
        ensure_dirs()
        build_master_index()
    elif args.command == "stats":
        ensure_dirs()
        build_stats()
    elif args.command == "profiles":
        ensure_dirs()
        generate_client_profiles()
    elif args.command == "all":
        raise SystemExit(run_all(args.subjects, args.topk_per_emotion, args.min_frame_gap, args.with_profiles))


if __name__ == "__main__":
    main()
