# framework/multimodal/function.py
import re
import json
import yaml
import os
import glob
import random
import math
import hashlib
import csv
import tempfile
from datetime import datetime, timezone
from openai import OpenAI
import numpy as np

from local_text_agent import get_local_text_agent


CURRENT_MODEL = ""
LLM_BACKEND = "api"
EMOTION_SET = ["sadness", "anger", "disgust", "surprise", "happiness", "fear", "neutral"]
EMOTION_ZH_MAP = {
    "sadness": "悲伤",
    "anger": "愤怒",
    "disgust": "厌恶",
    "surprise": "惊讶",
    "happiness": "开心",
    "fear": "恐惧",
    "neutral": "中性",
}
ACT_POOL_BY_EMO = {
    "sadness": [
        "眉部=内侧上扬;眼部=下视停顿;嘴部=嘴角下压",
        "眉部=轻度紧锁;眼部=目光下垂;颌颚=轻微松垮",
        "眼部=眨眼变慢;嘴部=抿嘴后下压;颌颚=轻度放松",
        "眉部=短暂下压;眼部=视线回避;嘴部=轻叹后闭合",
        "眼部=湿润感停顿;嘴部=低幅度下弯;颌颚=轻微后收",
        "眉部=轻内收;眼部=远眺停顿;嘴部=唇角下坠",
        "眼部=下视并停顿;鼻部=轻皱;嘴部=短暂抿紧",
        "眉部=轻度内收;颌颚=松垮;嘴部=低能量吐气",
    ],
    "anger": [
        "眉部=明显压低;眼部=凝视;颌颚=咬紧",
        "眉部=紧锁;眼部=短促扫视;嘴部=抿紧",
        "鼻部=轻皱;眼部=前探凝视;颌颚=绷紧",
        "眉部=下压并收拢;嘴部=压线;颌颚=前顶",
        "眼部=瞳孔注视增强;鼻部=扩张;嘴部=短暂上提后压住",
        "眉部=强压;眼部=不眨眼停留;颌颚=紧咬",
        "眼部=快速回扫;嘴部=紧闭;颌颚=轻震",
        "眉部=收拢下压;鼻部=皱起;嘴部=抿压",
    ],
    "disgust": [
        "鼻部=皱起;嘴部=上唇抬起;眼部=短暂回避",
        "鼻部=轻皱;嘴部=偏侧下压;眉部=轻蹙",
        "嘴部=唇角后拉;鼻部=收缩;眼部=眯起",
        "鼻部=明显皱起;嘴部=上提后闭合;颌颚=后缩",
        "眼部=短时眯眼;鼻部=皱缩;嘴部=抿压",
        "嘴部=轻微撇嘴;鼻部=皱起;眼部=侧视",
        "鼻部=皱起停留;眉部=轻压;嘴部=上唇紧缩",
        "眼部=回避并停顿;鼻部=收紧;嘴部=下压",
    ],
    "surprise": [
        "眉部=上扬;眼部=睁大;嘴部=微张",
        "眼部=迅速睁大;眉部=抬升;颌颚=下落",
        "眉部=短时上挑;眼部=前探;嘴部=吸气微开",
        "眼部=快速聚焦;嘴部=轻张后闭合;眉部=上提",
        "眉部=抬高并停顿;眼部=圆睁;鼻部=轻扩张",
        "眼部=瞬时扩大;颌颚=松开;嘴部=短促张口",
        "眉部=上扬后回落;眼部=凝住;嘴部=微启",
        "眼部=前探停留;眉部=抬升;嘴部=轻吸气",
    ],
    "happiness": [
        "嘴部=嘴角上扬;眼部=眼角收缩;眉部=放松",
        "嘴部=轻笑上提;眼部=柔和眯起;颌颚=放松",
        "眼部=笑意停留;嘴部=上扬并放松;鼻部=自然",
        "嘴部=上扬后停留;眉部=舒展;眼部=稳定注视",
        "眼部=细小笑纹;嘴部=微笑闭合;颌颚=自然下垂",
        "眉部=轻扬;嘴部=轻笑;眼部=温和停留",
        "嘴部=上扬并轻抿;眼部=放松;鼻部=自然",
        "眼部=柔和弯起;嘴部=微笑上提;眉部=平展",
    ],
    "fear": [
        "眉部=上抬并内收;眼部=睁大;嘴部=拉平",
        "眼部=警觉扫视;颌颚=绷紧;嘴部=轻抿",
        "眉部=抬高停顿;眼部=回避;鼻部=轻扩张",
        "眼部=快速眨动;嘴部=张合不稳;颌颚=后收",
        "眉部=轻扬内收;眼部=注视不稳;嘴部=压线",
        "眼部=前探后回避;颌颚=紧绷;鼻部=轻皱",
        "眉部=上抬;眼部=停顿凝住;嘴部=轻度下压",
        "眼部=快速扫视;嘴部=轻开后抿紧;颌颚=紧缩",
    ],
    "neutral": [
        "眉部=自然;眼部=稳定注视;嘴部=闭合放松",
        "眼部=平稳;嘴部=自然闭合;颌颚=放松",
        "眉部=平展;眼部=注视稳定;鼻部=自然",
        "眼部=轻微移动;嘴部=平直;颌颚=自然",
        "眉部=轻放松;眼部=停留;嘴部=轻抿",
        "眼部=正常眨眼;嘴部=自然;颌颚=松弛",
        "眉部=平稳;眼部=对视后回落;嘴部=闭合",
        "眼部=稳定前视;嘴部=中性平直;鼻部=自然",
    ],
}
_EMBED_MODEL = None
_EMBED_MODEL_PATH = None
_EMBED_MODEL_DEVICE = None
_EMBED_DISABLED_REASON = None
_EMBED_CACHE = {}
_STATIC_EMBED_KEYS = set()
_EMBED_CACHE_LOADED_PATH = None
_HOMEWORK_ACTIVITY_CACHE = {}
_REFERENCE_HOMEWORK_CACHE = {}
_PIC_EMBED_MODEL = None
_PIC_EMBED_MODEL_PATH = None
_PIC_EMBED_MODEL_DEVICE = None
_PIC_RETRIEVAL_STATE = {
    "enabled": False,
    "cfg": {},
    "emo_index": {},
    "metadata_by_emo": {},
    "embedding_index": {},
    "subject_profiles": [],
    "subject_profile_map": {},
    "client_profiles": {},
    "lock_cache": {},
}
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "runs", "multimodal")
DEFAULT_PROCESS_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "process")
DEFAULT_DATASET_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "datasets")
DEFAULT_DATASET_COMPAIR_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "datasets_compair")
DEFAULT_SUMMARY_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "summary")
DEFAULT_CONTINUITY_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "continuity")
DEFAULT_TRAIN_BASE_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "trajectories")
DEFAULT_HOMEWORK_ACTIVITY_PATH = os.path.join(BASE_DIR, "data", "Homework", "activity.csv")

HOMEWORK_AC_LABELS = {
    "0": "运动",
    "1": "工作与教育",
    "2": "休闲",
    "3": "日常生活",
    "4": "实用",
    "5": "社交",
}

HOMEWORK_DIFFICULTY_LABELS = {
    "0": "低",
    "1": "中",
    "2": "高",
}


def format_patient_emotion_action(emo, act):
    """将来访者情绪动作格式化为中英文双语字符串（用于 prompt 注入展示）。"""
    emo_en = str(emo or "neutral").strip().lower() or "neutral"
    emo_zh = EMOTION_ZH_MAP.get(emo_en, "未知")
    act_text = str(act or "").strip() or "无明显动作"
    return f"情绪:{emo_zh}({emo_en}), 动作:{act_text}"


def _normalize_gender(gender):
    s = str(gender or "").strip().lower()
    if s in {"男", "male", "m", "man", "boy"}:
        return "男"
    if s in {"女", "female", "f", "woman", "girl"}:
        return "女"
    return ""


def _safe_int(value):
    try:
        return int(float(value))
    except Exception:
        return None


def _extract_client_gender_age(client_profile):
    profile = client_profile if isinstance(client_profile, dict) else {}
    static_traits = profile.get("static_traits", {})
    if not isinstance(static_traits, dict):
        static_traits = {}
    gender = (
        profile.get("gender")
        or static_traits.get("gender")
        or profile.get("sex")
        or static_traits.get("sex")
        or ""
    )
    age = profile.get("age", None)
    if age in [None, ""]:
        age = static_traits.get("age", None)
    return {
        "gender": _normalize_gender(gender),
        "age": _safe_int(age),
    }


def _build_emotion_image_index(pic_root):
    index = {}
    if not os.path.isdir(pic_root):
        return index
    for root, _, files in os.walk(pic_root):
        emo = os.path.basename(root).strip().lower()
        if emo not in EMOTION_SET:
            continue
        items = []
        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            items.append(os.path.join(root, fn))
        if items:
            index[emo] = sorted(items)
    return index


def _build_image_metadata_index(pic_root, metadata_glob):
    by_emo = {emo: [] for emo in EMOTION_SET}
    for meta_path in sorted(glob.glob(metadata_glob or "")):
        try:
            with open(meta_path, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    emo = str(row.get("Emotion_Label", "")).strip().lower()
                    image_name = str(row.get("Image_Name", "")).strip()
                    subject_id = str(row.get("Subject_ID", "")).strip()
                    if emo not in EMOTION_SET or not image_name or not subject_id:
                        continue
                    image_path = os.path.join(pic_root, subject_id, emo, image_name)
                    if not os.path.isfile(image_path):
                        continue
                    semantic = str(row.get("Semantic_Description", "")).strip()
                    physical = str(row.get("Physical_Action_Details", "")).strip()
                    score = str(row.get("Expression_Score", "")).strip()
                    match_text = (
                        f"情绪:{EMOTION_ZH_MAP.get(emo, emo)}; "
                        f"语义:{semantic or '无'}; 动作:{physical or '无'}; 强度:{score or '未知'}"
                    )
                    by_emo.setdefault(emo, []).append(
                        {
                            "image_path": image_path,
                            "subject_id": subject_id,
                            "emotion_label": emo,
                            "semantic_description": semantic,
                            "physical_action_details": physical,
                            "expression_score": score,
                            "match_text": match_text,
                        }
                    )
        except Exception:
            continue

    known = {
        item["image_path"]
        for items in by_emo.values()
        for item in items
        if isinstance(item, dict) and item.get("image_path")
    }
    for root, _, files in os.walk(pic_root):
        emo = os.path.basename(root).strip().lower()
        if emo not in EMOTION_SET:
            continue
        subject_id = os.path.basename(os.path.dirname(root))
        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            image_path = os.path.join(root, fn)
            if image_path in known:
                continue
            by_emo.setdefault(emo, []).append(
                {
                    "image_path": image_path,
                    "subject_id": subject_id,
                    "emotion_label": emo,
                    "semantic_description": "",
                    "physical_action_details": "",
                    "expression_score": "",
                    "match_text": f"情绪:{EMOTION_ZH_MAP.get(emo, emo)}; 动作:无",
                }
            )
    for emo in list(by_emo.keys()):
        by_emo[emo] = sorted(by_emo[emo], key=lambda x: x["image_path"])
    return by_emo


def _load_pic_subject_profiles(csv_path):
    out = []
    if not csv_path or not os.path.isfile(csv_path):
        return out
    try:
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sid = str(row.get("Subject_ID", "")).strip()
                if not sid:
                    continue
                out.append(
                    {
                        "subject_id": sid,
                        "gender": _normalize_gender(row.get("Gender", "")),
                        "age": _safe_int(row.get("Age", None)),
                    }
                )
    except Exception:
        return []
    return out


def _build_subject_profile_map(subject_profiles):
    out = {}
    for item in subject_profiles or []:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("subject_id", "")).strip()
        if sid:
            out[sid] = item
    return out


def _load_dialogue_client_profiles(json_path):
    out = {}
    if not json_path or not os.path.isfile(json_path):
        return out
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return out
    if not isinstance(data, list):
        return out
    for item in data:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("client_id", item.get("id", ""))).strip()
        if not cid:
            continue
        out[cid] = _extract_client_gender_age(item)
        out[cid]["client_id"] = cid
    return out


def _select_locked_subject_id(style_id, client_id, client_profile, cfg, state):
    subject_lock_scope = str(cfg.get("subject_lock_scope", "style_client") or "style_client")
    age_window_primary = float(cfg.get("age_window_primary", 5.0) or 5.0)
    age_window_fallback = float(cfg.get("age_window_fallback", 12.0) or 12.0)
    key = f"{style_id}:{client_id}" if subject_lock_scope == "style_client" else str(client_id)
    lock_cache = state["lock_cache"]
    if key in lock_cache:
        return lock_cache[key]

    subject_profiles = state.get("subject_profiles", [])
    if not subject_profiles:
        lock_cache[key] = ""
        return ""

    client_profiles = state.get("client_profiles", {})
    client_info = dict(client_profiles.get(str(client_id), {}))
    client_info.update({k: v for k, v in _extract_client_gender_age(client_profile).items() if v not in [None, ""]})
    c_gender = client_info.get("gender", "")
    c_age = client_info.get("age", None)

    same_gender = [x for x in subject_profiles if x.get("gender", "") == c_gender] if c_gender else []
    candidates = same_gender if same_gender else list(subject_profiles)
    if c_age is not None:
        with_age = [x for x in candidates if isinstance(x.get("age", None), int)]
        if with_age:
            primary = [x for x in with_age if abs(int(x["age"]) - c_age) <= age_window_primary]
            if primary:
                candidates = primary
            else:
                fallback = [x for x in with_age if abs(int(x["age"]) - c_age) <= age_window_fallback]
                candidates = fallback if fallback else with_age
    candidates = sorted(candidates, key=lambda x: str(x.get("subject_id", "")))
    if not candidates:
        lock_cache[key] = ""
        return ""
    seed = f"{key}-subject_pick"
    hashed = int(hashlib.md5(seed.encode("utf-8")).hexdigest(), 16)
    picked = candidates[hashed % len(candidates)]
    subject_id = str(picked.get("subject_id", "")).strip()
    lock_cache[key] = subject_id
    return subject_id


def _resolve_embedding_device(embedding_device):
    dev = str(embedding_device or "auto").strip().lower()
    if dev in {"cpu", "cuda"}:
        if dev == "cuda":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                return "cpu"
        return dev
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _load_pic_embed_model(model_path, embedding_device):
    global _PIC_EMBED_MODEL, _PIC_EMBED_MODEL_PATH, _PIC_EMBED_MODEL_DEVICE
    if not model_path:
        return None
    resolved_device = _resolve_embedding_device(embedding_device)
    if (
        _PIC_EMBED_MODEL is not None
        and _PIC_EMBED_MODEL_PATH == model_path
        and _PIC_EMBED_MODEL_DEVICE == resolved_device
    ):
        return _PIC_EMBED_MODEL
    try:
        from sentence_transformers import SentenceTransformer
        _PIC_EMBED_MODEL = SentenceTransformer(model_path, device=resolved_device)
        _PIC_EMBED_MODEL_PATH = model_path
        _PIC_EMBED_MODEL_DEVICE = resolved_device
        print(f"[*] 图片检索 embedding 模型已加载: {model_path} | device={resolved_device}")
        return _PIC_EMBED_MODEL
    except Exception as e:
        print(f"[提示] 图片检索 embedding 模型加载失败，回退哈希选图: {e}")
        _PIC_EMBED_MODEL = None
        _PIC_EMBED_MODEL_PATH = model_path
        _PIC_EMBED_MODEL_DEVICE = resolved_device
        return None


def _build_embedding_index(metadata_by_emo, embed_model):
    out = {}
    if embed_model is None:
        return out
    for emo, items in (metadata_by_emo or {}).items():
        if not items:
            continue
        texts = [it.get("match_text", "") for it in items]
        try:
            embs = embed_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        except Exception:
            continue
        if embs is None or len(embs) == 0:
            continue
        subject_indices = {}
        for idx, item in enumerate(items):
            sid = str(item.get("subject_id", "")).strip()
            if not sid:
                continue
            subject_indices.setdefault(sid, []).append(idx)
        out[emo] = {
            "items": items,
            "matrix": np.asarray(embs, dtype=np.float32),
            "subject_indices": {sid: np.asarray(v, dtype=np.int32) for sid, v in subject_indices.items()},
        }
    return out


def _build_pic_query_text(emo, client_act):
    emo_en = str(emo or "").strip().lower()
    emo_zh = EMOTION_ZH_MAP.get(emo_en, emo_en or "未知")
    act = str(client_act or "").strip() or "无明显动作"
    return f"来访者当前情绪:{emo_zh}; 多模态动作:{act}"


def init_pic_retrieval_from_config(config):
    image_cfg = config.get("image_retrieval", {}) if isinstance(config, dict) else {}
    if not isinstance(image_cfg, dict):
        image_cfg = {}
    enabled = bool(image_cfg.get("enabled", False))
    _PIC_RETRIEVAL_STATE["enabled"] = enabled
    _PIC_RETRIEVAL_STATE["cfg"] = image_cfg
    _PIC_RETRIEVAL_STATE["lock_cache"] = {}
    if not enabled:
        print("[*] 图片检索: 关闭")
        return

    pic_root = str(image_cfg.get("pic_root", "") or "").strip()
    metadata_glob = str(image_cfg.get("metadata_glob", "") or "").strip()
    pic_profile_csv = str(image_cfg.get("pic_profile_csv", "") or "").strip()
    client_profile_json = str(image_cfg.get("client_profile_json", "") or "").strip()
    embedding_model_path = str(image_cfg.get("embedding_model_path", "") or "").strip()
    embedding_device = str(image_cfg.get("embedding_device", "auto") or "auto").strip()

    _PIC_RETRIEVAL_STATE["emo_index"] = _build_emotion_image_index(pic_root)
    _PIC_RETRIEVAL_STATE["metadata_by_emo"] = _build_image_metadata_index(pic_root, metadata_glob)
    _PIC_RETRIEVAL_STATE["subject_profiles"] = _load_pic_subject_profiles(pic_profile_csv)
    _PIC_RETRIEVAL_STATE["subject_profile_map"] = _build_subject_profile_map(_PIC_RETRIEVAL_STATE["subject_profiles"])
    _PIC_RETRIEVAL_STATE["client_profiles"] = _load_dialogue_client_profiles(client_profile_json)

    embed_model = _load_pic_embed_model(embedding_model_path, embedding_device) if embedding_model_path else None
    _PIC_RETRIEVAL_STATE["embedding_index"] = _build_embedding_index(
        _PIC_RETRIEVAL_STATE["metadata_by_emo"],
        embed_model,
    )
    print(
        "[*] 图片检索初始化完成: "
        f"enabled={enabled} subjects={len(_PIC_RETRIEVAL_STATE['subject_profiles'])} "
        f"metadata_emotions={sum(1 for v in _PIC_RETRIEVAL_STATE['metadata_by_emo'].values() if v)}"
    )


def select_client_image(style_id, client_id, client_profile, emo, act):
    state = _PIC_RETRIEVAL_STATE
    if not state.get("enabled"):
        return {"pic_path": "", "locked_subject_id": "", "match_mode": "disabled"}

    cfg = state.get("cfg", {})
    emo_norm = str(emo or "").strip().lower()
    if emo_norm not in EMOTION_SET:
        emo_norm = "neutral"
    client_id_str = str(client_id)
    subject_id = _select_locked_subject_id(
        style_id=style_id,
        client_id=client_id_str,
        client_profile=client_profile,
        cfg=cfg,
        state=state,
    )
    pick_key = f"{style_id}:{client_id_str}:{emo_norm}:{act}"
    topk = int(cfg.get("topk", 5) or 5)
    pic_path = ""
    match_mode = "hash"

    embedding_index = state.get("embedding_index", {})
    if emo_norm in embedding_index and _PIC_EMBED_MODEL is not None:
        try:
            q_vec = _PIC_EMBED_MODEL.encode(
                [_build_pic_query_text(emo_norm, act)],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            q_vec = np.asarray(q_vec[0], dtype=np.float32)
            pack = embedding_index.get(emo_norm, {})
            scores = np.matmul(pack["matrix"], q_vec)
            candidate_indices = pack.get("subject_indices", {}).get(subject_id)
            if candidate_indices is None or candidate_indices.size == 0:
                candidate_indices = np.arange(scores.shape[0], dtype=np.int32)
            cand_scores = scores[candidate_indices]
            if cand_scores.size > 0:
                k = max(1, min(int(topk), cand_scores.shape[0]))
                top_local = np.argpartition(cand_scores, -k)[-k:]
                top_local = top_local[np.argsort(cand_scores[top_local])[::-1]]
                hashed = int(hashlib.md5(pick_key.encode("utf-8")).hexdigest(), 16)
                picked_local = int(top_local[hashed % k])
                picked = int(candidate_indices[picked_local])
                pic_path = str(pack["items"][picked]["image_path"])
                match_mode = "embedding"
        except Exception:
            pic_path = ""

    if not pic_path:
        candidates = []
        for item in state.get("metadata_by_emo", {}).get(emo_norm, []):
            if subject_id and str(item.get("subject_id", "")).strip() != subject_id:
                continue
            image_path = str(item.get("image_path", "")).strip()
            if image_path and os.path.isfile(image_path):
                candidates.append(image_path)
        if not candidates:
            candidates = state.get("emo_index", {}).get(emo_norm, [])
        if candidates:
            hashed = int(hashlib.md5(pick_key.encode("utf-8")).hexdigest(), 16)
            pic_path = sorted(candidates)[hashed % len(candidates)]

    return {
        "pic_path": pic_path,
        "locked_subject_id": subject_id,
        "match_mode": match_mode,
    }


def _build_openai_client(api_key=None, base_url=None):
    """
    从环境变量构造 OpenAI Client，避免在代码中硬编码密钥。
    支持：
    - OPENAI_API_KEY
    - OPENAI_BASE_URL（可选）
    """
    api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    base_url = base_url or os.getenv("OPENAI_BASE_URL")
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)


client = _build_openai_client()


def _configure_local_agent_from_config(config):
    local_cfg = config.get("local_agent", {}) if isinstance(config, dict) else {}
    if not isinstance(local_cfg, dict):
        local_cfg = {}

    env_map = {
        "LOCAL_AGENT_BASE_MODEL": local_cfg.get("base_model"),
        "LOCAL_AGENT_DEVICE": local_cfg.get("device"),
        "LOCAL_THERAPIST_LORA": local_cfg.get("therapist_lora"),
        "LOCAL_STRATEGY_LORA": local_cfg.get("strategy_lora"),
        "LOCAL_TOOL_LORA": local_cfg.get("tool_lora"),
        "LOCAL_HOMEWORK_LORA": local_cfg.get("homework_lora"),
        "LOCAL_VL_THERAPIST_ENABLED": local_cfg.get("vl_therapist_enabled"),
        "LOCAL_VL_THERAPIST_BASE_MODEL": local_cfg.get("vl_therapist_base_model"),
        "LOCAL_VL_THERAPIST_LORA": local_cfg.get("vl_therapist_lora"),
        "LOCAL_VL_THERAPIST_DEVICE": local_cfg.get("vl_therapist_device"),
        "LOCAL_THERAPIST_MAX_NEW_TOKENS": local_cfg.get("therapist_max_new_tokens"),
        "LOCAL_STRATEGY_MAX_NEW_TOKENS": local_cfg.get("strategy_max_new_tokens"),
        "LOCAL_TOOL_MAX_NEW_TOKENS": local_cfg.get("tool_max_new_tokens"),
        "LOCAL_HOMEWORK_MAX_NEW_TOKENS": local_cfg.get("homework_max_new_tokens"),
        "LOCAL_THERAPIST_TEMPERATURE": local_cfg.get("therapist_temperature"),
        "LOCAL_STRATEGY_TEMPERATURE": local_cfg.get("strategy_temperature"),
        "LOCAL_TOOL_TEMPERATURE": local_cfg.get("tool_temperature"),
        "LOCAL_HOMEWORK_TEMPERATURE": local_cfg.get("homework_temperature"),
        "LOCAL_THERAPIST_TOP_P": local_cfg.get("therapist_top_p"),
        "LOCAL_STRATEGY_TOP_P": local_cfg.get("strategy_top_p"),
        "LOCAL_TOOL_TOP_P": local_cfg.get("tool_top_p"),
        "LOCAL_HOMEWORK_TOP_P": local_cfg.get("homework_top_p"),
        "LOCAL_THERAPIST_DO_SAMPLE": local_cfg.get("therapist_do_sample"),
        "LOCAL_STRATEGY_DO_SAMPLE": local_cfg.get("strategy_do_sample"),
        "LOCAL_TOOL_DO_SAMPLE": local_cfg.get("tool_do_sample"),
        "LOCAL_HOMEWORK_DO_SAMPLE": local_cfg.get("homework_do_sample"),
    }
    for env_key, value in env_map.items():
        if value is None:
            continue
        os.environ[env_key] = str(value)


def setup_llm_from_config(config):
    """
    从 config.yaml 的 llm 段读取模型配置：
    llm:
      model: ""
      api_key: ""
      base_url: ""
    若缺失则回退环境变量。
    """
    global client, CURRENT_MODEL, LLM_BACKEND

    llm_cfg = config.get("llm", {}) if isinstance(config, dict) else {}
    if not isinstance(llm_cfg, dict):
        llm_cfg = {}

    LLM_BACKEND = str(llm_cfg.get("backend", "api") or "api").strip().lower()
    cfg_api_key = llm_cfg.get("api_key") or None
    cfg_base_url = llm_cfg.get("base_url") or None
    cfg_model = llm_cfg.get("model") or None

    client = _build_openai_client(api_key=cfg_api_key, base_url=cfg_base_url)
    CURRENT_MODEL = cfg_model or os.getenv("OPENAI_MODEL", "")
    if LLM_BACKEND == "local_router":
        _configure_local_agent_from_config(config)
    print(f"[*] llm backend: {LLM_BACKEND}")

def load_config(yaml_path):
    """加载超参数配置文件 config.yaml"""
    with open(yaml_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def load_prompts(prompt_dir):
    """
    加载 prompt 目录下所有 yaml 文件并合并为一个字典。
    后加载的文件在同名键上会覆盖先加载文件。
    """
    merged = {}
    if not os.path.isdir(prompt_dir):
        raise FileNotFoundError(f"Prompt 目录不存在: {prompt_dir}")

    yaml_files = sorted(
        f for f in os.listdir(prompt_dir) if f.endswith(".yaml") or f.endswith(".yml")
    )
    for filename in yaml_files:
        path = os.path.join(prompt_dir, filename)
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            continue
        merged.update(data)
    return merged

# 将单个查询改为加载所有数据，直接返回列表
def load_all_clients(json_path):
    """从统一的 JSON 文件中加载所有来访者档案"""
    with open(json_path, 'r', encoding='utf-8') as f:
        clients_data = json.load(f)
    return clients_data

# 新增解析 config.yaml 中 style 的函数
def get_style_ids_from_config(config):
    """解析 config.yaml 中的 style_ids；兼容旧版单个 style 字段。"""
    hyperparams = config.get("hyperparameters", {}) if isinstance(config, dict) else {}
    if not isinstance(hyperparams, dict):
        hyperparams = {}

    raw_styles = hyperparams.get("style_ids", None)
    if raw_styles is None:
        raw_styles = [hyperparams.get("style", 0)]
    elif not isinstance(raw_styles, list):
        raw_styles = [raw_styles]

    parsed = []
    seen = set()
    for item in raw_styles:
        try:
            style_id = int(item)
        except (TypeError, ValueError):
            continue
        if style_id < 0:
            continue
        if style_id in seen:
            continue
        seen.add(style_id)
        parsed.append(style_id)
    return parsed or [0]


def get_style_from_config(config):
    """解析 config.yaml 中的 style 选项并根据索引提取具体的风格描述"""
    style_data = config.get("style_list", [])
    
    # 兼容传入的是 JSON 字符串列表或直接是 YAML 列表
    if isinstance(style_data, str):
        try:
            style_list = json.loads(style_data)
        except json.JSONDecodeError:
            print("[警告] config.yaml 中的 style 无法解析为 JSON 列表。")
            style_list = []
    elif isinstance(style_data, list):
        style_list = style_data
    else:
        style_list = []
        
    # 获取索引；多 style 时默认返回第一个，供旧逻辑兼容使用
    style_idx = get_style_id_from_config(config)
    
    if 0 <= style_idx < len(style_list):
        return style_list[style_idx]
    return "默认沟通风格"


def normalize_client_profile(raw_client):
    """
    将 data/Client_Case/clients_profile.json 的原始结构映射成 interaction 需要的字段。
    """
    client_info = raw_client.get("client_info", {}) if isinstance(raw_client, dict) else {}
    if not isinstance(client_info, dict):
        client_info = {}
    raw_situations = raw_client.get("situations", []) if isinstance(raw_client, dict) else []

    # client_prompt_1 对应外层字段；兼容旧版 client_info 结构
    history = raw_client.get("growth_experiences", "") if isinstance(raw_client, dict) else ""
    core_belief = raw_client.get("core_beliefs", "") if isinstance(raw_client, dict) else ""
    problem = raw_client.get("main_problem", "") if isinstance(raw_client, dict) else ""
    if history in [None, ""]:
        history = client_info.get("growth_experiences", "")
    if core_belief in [None, ""]:
        core_belief = client_info.get("core_beliefs", "")
    if problem in [None, ""]:
        problem = client_info.get("main_problem", "")

    def _to_prompt_text(v):
        if isinstance(v, list):
            parts = [str(x).strip() for x in v if str(x).strip()]
            return "；".join(parts)
        if v is None:
            return ""
        return str(v)

    history = _to_prompt_text(history)
    core_belief = _to_prompt_text(core_belief)
    problem = _to_prompt_text(problem)

    normalized_situations = []
    if isinstance(raw_situations, list):
        for item in raw_situations:
            ccd = item.get("ccd", {}) if isinstance(item, dict) else {}
            if not isinstance(ccd, dict):
                ccd = {}
            normalized_situations.append({
                "intermediate_belief": ccd.get("中间信念", ""),
                "strategies": ccd.get("补偿策略", ""),
                "situation": ccd.get("情境", ""),
                "automatic_thought": ccd.get("自动思维", ""),
                "emotion": "、".join(ccd.get("情绪", [])) if isinstance(ccd.get("情绪", []), list) else str(ccd.get("情绪", "")),
                "behavior": ccd.get("行为反应", "")
            })

    return {
        "id": raw_client.get("client_id", "Unknown_Client"),
        "history": history if history is not None else "",
        "core_belief": core_belief if core_belief is not None else "",
        "problem": problem if problem is not None else "",
        "situations": normalized_situations
    }


def pick_situation_for_session(client_profile, session_num):
    """
    session1 不使用 situations。
    session2~6 使用 situations[0]~situations[4]。
    若长度不足，回退到最后一个 situations[-1]。
    """
    situations = client_profile.get("situations", [])
    if session_num <= 1:
        return {}
    if not situations:
        return {}

    target_index = session_num - 2
    chosen_index = min(target_index, len(situations) - 1)
    return situations[chosen_index] if isinstance(situations[chosen_index], dict) else {}


def ensure_parent_dir(file_path):
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def append_jsonl(file_path, row):
    ensure_parent_dir(file_path)
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(file_path, obj):
    ensure_parent_dir(file_path)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def utc_ts():
    return datetime.now(timezone.utc).isoformat()


def safe_path_component(value):
    text = str(value).strip() if value is not None else ""
    if not text:
        return "unknown"
    text = text.replace("/", "_").replace("\\", "_")
    text = re.sub(r"\s+", "_", text)
    return text[:120]


def build_structured_session_path(base_dir, style_id, client_id, session_num, ext="jsonl"):
    style_dir = safe_path_component(style_id)
    client_dir = safe_path_component(client_id)
    ext = str(ext).strip().lstrip(".") or "jsonl"
    return os.path.join(base_dir, style_dir, client_dir, f"session{session_num}.{ext}")


def build_client_turn_log_path(config, style_id, client_id, session_num):
    output_cfg = config.get("output", {}) if isinstance(config, dict) else {}
    base_dir = (
        output_cfg.get("process_base_dir")
        or output_cfg.get("dialogue_base_dir")
        or DEFAULT_PROCESS_DIR
    ) if isinstance(output_cfg, dict) else DEFAULT_PROCESS_DIR
    return build_structured_session_path(base_dir, style_id, client_id, session_num, ext="jsonl")


def build_client_train_base_path(config, style_id, client_id, session_num):
    output_cfg = config.get("output", {}) if isinstance(config, dict) else {}
    base_dir = output_cfg.get("train_base_dir", DEFAULT_TRAIN_BASE_DIR) if isinstance(output_cfg, dict) else DEFAULT_TRAIN_BASE_DIR
    return build_structured_session_path(base_dir, style_id, client_id, session_num, ext="jsonl")

def build_client_dataset_path(config, style_id, client_id, session_num):
    output_cfg = config.get("output", {}) if isinstance(config, dict) else {}
    base_dir = output_cfg.get("dataset_base_dir", DEFAULT_DATASET_DIR) if isinstance(output_cfg, dict) else DEFAULT_DATASET_DIR
    return build_structured_session_path(base_dir, style_id, client_id, session_num, ext="json")


def build_client_dataset_compair_path(config, style_id, client_id, session_num):
    output_cfg = config.get("output", {}) if isinstance(config, dict) else {}
    base_dir = output_cfg.get("datasets_compair_base_dir", DEFAULT_DATASET_COMPAIR_DIR) if isinstance(output_cfg, dict) else DEFAULT_DATASET_COMPAIR_DIR
    return build_structured_session_path(base_dir, style_id, client_id, session_num, ext="json")


def build_client_summary_path(config, style_id, client_id, session_num):
    output_cfg = config.get("output", {}) if isinstance(config, dict) else {}
    base_dir = output_cfg.get("summary_base_dir", DEFAULT_SUMMARY_DIR) if isinstance(output_cfg, dict) else DEFAULT_SUMMARY_DIR
    return build_structured_session_path(base_dir, style_id, client_id, session_num, ext="jsonl")


def build_client_continuity_path(config, style_id, client_id, session_num):
    output_cfg = config.get("output", {}) if isinstance(config, dict) else {}
    base_dir = output_cfg.get("continuity_base_dir", DEFAULT_CONTINUITY_DIR) if isinstance(output_cfg, dict) else DEFAULT_CONTINUITY_DIR
    return build_structured_session_path(base_dir, style_id, client_id, session_num, ext="jsonl")


def map_dialogue_role_for_training(role):
    if role == "Client":
        return "user"
    if role == "Therapist":
        return "assistant"
    return role


def to_training_dataset_record(session_record):
    record = dict(session_record or {})
    history = record.get("dialogue_history", [])
    mapped = []
    if isinstance(history, list):
        for turn in history:
            if not isinstance(turn, dict):
                continue
            mapped.append({
                "role": map_dialogue_role_for_training(turn.get("role")),
                "content": turn.get("content", ""),
            })
    record["dialogue_history"] = mapped
    return record


def normalize_tool_id(value):
    text = str(value or "").strip()
    if not text:
        return ""
    if text.isdigit():
        return str(int(text))
    m = re.match(r"^0*(\d+)$", text)
    if m:
        return str(int(m.group(1)))
    return text


def load_tool_desc_map_from_library(tool_library):
    arr = tool_library.get("tools", []) if isinstance(tool_library, dict) else tool_library
    if not isinstance(arr, list):
        return {}
    out = {}
    for item in arr:
        if not isinstance(item, dict):
            continue
        tool_id = normalize_tool_id(item.get("tool_id"))
        if not tool_id:
            continue
        desc = str(item.get("description_and_trigger", "") or "").strip()
        if not desc:
            desc = str(item.get("content_description", "") or "").strip()
        if desc:
            out[tool_id] = desc
    return out


def build_compair_patient_emotion_action(emo, act):
    emo_text = str(emo or "").strip()
    act_text = str(act or "").strip()
    if not emo_text and not act_text:
        return ""
    return f"情绪:{emo_text}, 动作:{act_text}"


def windowed_history(dialogue_history, history_window_messages):
    if not isinstance(dialogue_history, list):
        return []
    try:
        window = int(history_window_messages)
    except (TypeError, ValueError):
        window = 0
    if window <= 0:
        return dialogue_history
    return dialogue_history[-window:]


def get_latest_client_reply(dialogue_history):
    if not isinstance(dialogue_history, list):
        return ""
    for turn in reversed(dialogue_history):
        if not isinstance(turn, dict):
            continue
        if turn.get("role") == "Client":
            return str(turn.get("content", "")).strip()
    return ""


def get_style_id_from_config(config):
    return get_style_ids_from_config(config)[0]


def parse_session_sequence(raw_value):
    if isinstance(raw_value, list):
        seq = raw_value
    else:
        seq = [raw_value]

    parsed = []
    for item in seq:
        try:
            session_num = int(item)
        except (TypeError, ValueError):
            continue
        if session_num < 1:
            continue
        parsed.append(session_num)

    deduped = []
    seen = set()
    for session_num in parsed:
        if session_num in seen:
            continue
        seen.add(session_num)
        deduped.append(session_num)
    return deduped or [1]


def normalize_text_for_bleed(text):
    if not isinstance(text, str):
        return ""
    return re.sub(r"[\s，。；、：:,.!?！？（）()\"'“”‘’\-\[\]{}]+", "", text).strip().lower()


def is_extraction_bleed(ext_target, extracted_value, current_state_ccd):
    norm_val = normalize_text_for_bleed(extracted_value)
    if not norm_val:
        return False
    for k, v in current_state_ccd.items():
        if k == ext_target:
            continue
        if normalize_text_for_bleed(v) == norm_val:
            return True
    return False


def retry_targeted_extraction(ext_target, stage_name, stage_instruction, therapist_text, client_text, current_state_ccd):
    retry_prompt = f"""
你是信息提取器。请只根据“本轮新增对话”抽取目标字段，禁止照抄已有字段内容。
目标字段：{ext_target}
当前阶段：{stage_name}
阶段任务：{stage_instruction}
已有字段（仅供避免重复）：{json.dumps(current_state_ccd, ensure_ascii=False)}
本轮新增对话：
Therapist: {therapist_text}
Client: {client_text}
请只输出 JSON：
{{
  "{ext_target}": "若本轮未提及则输出空字符串"
}}
"""
    retry_data = parse_json_safe(call_llm(retry_prompt, agent_name="strategy"))
    val = retry_data.get(ext_target, "")
    return val.strip() if isinstance(val, str) else ""


def build_output_paths(config, session_num):
    output_cfg = config.get("output", {}) if isinstance(config, dict) else {}
    run_id = output_cfg.get("run_id") if isinstance(output_cfg, dict) else None
    if not run_id:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    base_dir = output_cfg.get("base_dir", DEFAULT_OUTPUT_DIR) if isinstance(output_cfg, dict) else DEFAULT_OUTPUT_DIR
    turn_log_path = output_cfg.get("turn_log_path") if isinstance(output_cfg, dict) else None
    dataset_path = output_cfg.get("dataset_path") if isinstance(output_cfg, dict) else None
    summary_path = output_cfg.get("summary_path") if isinstance(output_cfg, dict) else None
    continuity_path = output_cfg.get("continuity_path") if isinstance(output_cfg, dict) else None

    turn_log_enabled = output_cfg.get("turn_log_enabled", True) if isinstance(output_cfg, dict) else True
    dataset_save_enabled = output_cfg.get("dataset_save_enabled", True) if isinstance(output_cfg, dict) else True
    train_base_enabled = output_cfg.get("train_base_enabled", True) if isinstance(output_cfg, dict) else True
    datasets_compair_enabled = output_cfg.get("datasets_compair_enabled", True) if isinstance(output_cfg, dict) else True
    train_base_path = output_cfg.get("train_base_path") if isinstance(output_cfg, dict) else None
    datasets_compair_path = output_cfg.get("datasets_compair_path") if isinstance(output_cfg, dict) else None
    process_base_dir = (
        output_cfg.get("process_base_dir")
        or output_cfg.get("dialogue_base_dir")
        or os.path.join(base_dir, "process")
    ) if isinstance(output_cfg, dict) else os.path.join(base_dir, "process")
    dataset_base_dir = output_cfg.get("dataset_base_dir", os.path.join(base_dir, "datasets")) if isinstance(output_cfg, dict) else os.path.join(base_dir, "datasets")
    datasets_compair_base_dir = output_cfg.get("datasets_compair_base_dir", os.path.join(base_dir, "datasets_compair")) if isinstance(output_cfg, dict) else os.path.join(base_dir, "datasets_compair")
    summary_base_dir = output_cfg.get("summary_base_dir", os.path.join(base_dir, "summary")) if isinstance(output_cfg, dict) else os.path.join(base_dir, "summary")
    continuity_base_dir = output_cfg.get("continuity_base_dir", os.path.join(base_dir, "continuity")) if isinstance(output_cfg, dict) else os.path.join(base_dir, "continuity")
    return {
        "run_id": run_id,
        "turn_log_enabled": bool(turn_log_enabled),
        "dataset_save_enabled": bool(dataset_save_enabled),
        "train_base_enabled": bool(train_base_enabled),
        "datasets_compair_enabled": bool(datasets_compair_enabled),
        "turn_log_path": turn_log_path,
        "train_base_path": train_base_path,
        "datasets_compair_path": datasets_compair_path,
        "process_base_dir": process_base_dir,
        "train_base_dir": output_cfg.get("train_base_dir", DEFAULT_TRAIN_BASE_DIR) if isinstance(output_cfg, dict) else DEFAULT_TRAIN_BASE_DIR,
        "dataset_base_dir": dataset_base_dir,
        "datasets_compair_base_dir": datasets_compair_base_dir,
        "summary_base_dir": summary_base_dir,
        "continuity_base_dir": continuity_base_dir,
        "dataset_path": dataset_path,
        "summary_path": summary_path,
        "continuity_path": continuity_path,
    }


class SafeFormatDict(dict):
    def __missing__(self, key):
        return "未记录"


CONTINUITY_FIELD_MAP = {
    "情绪状态": ["情绪状态", "情绪变化"],
    "情绪变化": ["情绪变化", "情绪状态"],
    "家庭作业": ["家庭作业"],
}


def build_continuity_view(continuity_state):
    raw = dict(continuity_state or {})
    view = dict(raw)
    for target_key, source_keys in CONTINUITY_FIELD_MAP.items():
        if target_key in view and view[target_key] not in [None, ""]:
            continue
        for src in source_keys:
            val = raw.get(src)
            if val not in [None, ""]:
                view[target_key] = val
                break
    return view


def extract_template_keys(text):
    if not isinstance(text, str) or not text:
        return set()
    return set(re.findall(r"\{([^{}]+)\}", text))


def build_session_continuity_state(session_playbook, continuity_state):
    needed_keys = set()
    for stage in session_playbook or []:
        if not isinstance(stage, dict):
            continue
        needed_keys |= extract_template_keys(stage.get("therapist_instruction", ""))
    continuity_view = build_continuity_view(continuity_state)
    scoped = {}
    for k in needed_keys:
        if k in continuity_view:
            scoped[k] = continuity_view[k]
    return scoped


def render_stage_instruction(raw_instruction, continuity_state, current_state_ccd, extra_context=None):
    if not isinstance(raw_instruction, str):
        return ""
    merged = SafeFormatDict()
    merged.update(continuity_state or {})
    merged.update(current_state_ccd or {})
    merged.update(extra_context or {})
    try:
        return raw_instruction.format_map(merged)
    except Exception:
        return raw_instruction


def load_continuity_state(path):
    if not path or not os.path.exists(path):
        return {}
    try:
        latest = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    latest = obj
        return latest
    except Exception:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}


def save_continuity_state(path, continuity_data):
    append_jsonl(path, continuity_data)


def extract_prev_state_from_continuity(meta_obj, client_key, expected_prev_session, style_id=None):
    if not isinstance(meta_obj, dict):
        return {}
    if isinstance(meta_obj.get("state"), dict) and meta_obj.get("latest_session") == expected_prev_session:
        cid = str(meta_obj.get("client_id", "")).strip()
        sid = str(meta_obj.get("style_id", "")).strip()
        style_ok = (style_id is None) or (not sid) or (sid == str(style_id))
        client_ok = (not cid) or (cid == str(client_key))
        if style_ok and client_ok:
            return dict(meta_obj.get("state", {}))
    old = meta_obj.get(str(client_key))
    if isinstance(old, dict) and old.get("latest_session") == expected_prev_session and isinstance(old.get("state"), dict):
        return dict(old.get("state", {}))
    return {}


def get_phase_for_stage_step(session_num, stage_step, phase_constraints):
    """
    根据 session + stage_step 映射到 early/mid/late。
    若未命中配置，返回 unknown。
    """
    session_key = f"session{session_num}"
    session_cfg = phase_constraints.get(session_key, {}) if isinstance(phase_constraints, dict) else {}

    for phase in ["early", "mid", "late"]:
        rng = session_cfg.get(phase)
        if isinstance(rng, list) and len(rng) == 2:
            start, end = rng
            if isinstance(start, int) and isinstance(end, int) and start <= stage_step <= end:
                return phase
    return "unknown"


def get_phase_for_turn(session_num, turn_count, phase_constraints):
    """
    兼容旧接口：历史调用按 turn_count 传入。
    """
    return get_phase_for_stage_step(session_num, turn_count, phase_constraints)


def sample_incongruence(turn_count, cfg, phase="unknown"):
    if not cfg.get("enabled", False):
        return {"triggered": False}
    if turn_count <= 1:
        return {"triggered": False}

    p_early = float(cfg.get("p_early", 0.10))
    p_mid = float(cfg.get("p_mid", 0.30))
    p_late = float(cfg.get("p_late", 0.18))

    if phase == "early":
        p = p_early
    elif phase == "mid":
        p = p_mid
    elif phase == "late":
        p = p_late
    else:
        # 配置未命中时的兜底：保持中等概率
        p = p_mid

    if random.random() >= p:
        return {"triggered": False}

    s = random.random()
    strength = "mild" if s < 0.70 else "medium" if s < 0.95 else "strong"
    return {"triggered": True, "type": "joint_emo_act", "strength": strength, "p_used": round(p, 3), "phase": phase}


def _sample_incongruent_emo(raw_emo, weights_cfg=None):
    raw = str(raw_emo or "neutral").strip().lower()
    candidates = [e for e in EMOTION_SET if e != raw]
    if not candidates:
        return raw

    # 情绪关系映射：用于“相反/相邻/其他”加权采样
    opposite_map = {
        "sadness": {"happiness"},
        "happiness": {"sadness", "fear"},
        "anger": {"neutral", "happiness"},
        "fear": {"happiness", "neutral"},
        "disgust": {"happiness", "neutral"},
        "surprise": {"neutral"},
        "neutral": {"anger", "happiness", "sadness"},
    }
    adjacent_map = {
        "sadness": {"fear", "neutral"},
        "happiness": {"surprise", "neutral"},
        "anger": {"disgust", "fear"},
        "fear": {"sadness", "surprise"},
        "disgust": {"anger", "sadness"},
        "surprise": {"fear", "happiness"},
        "neutral": {"surprise", "fear"},
    }

    wcfg = weights_cfg if isinstance(weights_cfg, dict) else {}
    w_opposite = float(wcfg.get("opposite", 0.65))
    w_adjacent = float(wcfg.get("adjacent", 0.25))
    w_other = float(wcfg.get("other", 0.10))
    # 防御：负值归零
    w_opposite = max(0.0, w_opposite)
    w_adjacent = max(0.0, w_adjacent)
    w_other = max(0.0, w_other)

    opp = opposite_map.get(raw, set())
    adj = adjacent_map.get(raw, set())
    weights = []
    for c in candidates:
        if c in opp:
            weights.append(w_opposite)
        elif c in adj:
            weights.append(w_adjacent)
        else:
            weights.append(w_other)

    if sum(weights) <= 0:
        return random.choice(candidates)
    return random.choices(candidates, weights=weights, k=1)[0]


def _sample_act_from_pool(emo, recent_acts=None, dedup_window=6):
    pool = ACT_POOL_BY_EMO.get(emo, ACT_POOL_BY_EMO.get("neutral", []))
    if not pool:
        return ""

    recent = []
    if isinstance(recent_acts, list) and dedup_window > 0:
        recent = recent_acts[-dedup_window:]
    candidates = [a for a in pool if a not in recent]
    chosen = random.choice(candidates if candidates else pool)

    if isinstance(recent_acts, list):
        recent_acts.append(chosen)
        if dedup_window > 0 and len(recent_acts) > dedup_window:
            del recent_acts[:-dedup_window]
    return chosen


def apply_incongruence(client_parsed, decision, recent_acts=None, dedup_window=6, emo_weights=None):
    if not decision.get("triggered"):
        return client_parsed, decision

    updated = dict(client_parsed)
    raw_emo = updated.get("emo", "neutral")
    chosen_emo = _sample_incongruent_emo(raw_emo, weights_cfg=emo_weights)
    chosen_act = _sample_act_from_pool(chosen_emo, recent_acts=recent_acts, dedup_window=max(0, int(dedup_window)))
    updated["emo"] = chosen_emo
    updated["act"] = chosen_act
    decision["type"] = "joint_emo_act"
    decision["raw_emo"] = raw_emo
    decision["chosen_emo"] = chosen_emo
    decision["chosen_act"] = chosen_act
    return updated, decision

def load_tool_library(tool_dir):
    """遍历 toollib 文件夹，加载所有工具配置。兼容 list 与 {"tools": [...]} 两种结构。"""
    tools = []
    if not os.path.exists(tool_dir):
        return tools

    required_keys = {"tool_id", "description_and_trigger", "therapist_instructions", "content_description", "applicable_stages"}

    def _is_valid_tool_obj(obj):
        if not isinstance(obj, dict):
            return False
        if not required_keys.issubset(set(obj.keys())):
            return False
        if obj.get("tool_id") in [None, ""]:
            return False
        if not isinstance(obj.get("applicable_stages"), list):
            return False
        return True

    for filename in os.listdir(tool_dir):
        if filename.endswith(".json"):
            filepath = os.path.join(tool_dir, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if isinstance(data, list):
                tools.extend([x for x in data if _is_valid_tool_obj(x)])
            elif isinstance(data, dict):
                if isinstance(data.get("tools"), list):
                    tools.extend([x for x in data.get("tools", []) if _is_valid_tool_obj(x)])
                else:
                    # 兼容单工具 JSON；跳过诸如 stage_whitelist 这类非工具字典
                    if _is_valid_tool_obj(data):
                        tools.append(data)

    # 去重（按 tool_id），保留首次出现
    dedup = {}
    for t in tools:
        tid = str(t.get("tool_id"))
        if tid not in dedup:
            dedup[tid] = t
    return list(dedup.values())

def build_session_playbook(prompts_dict, session_prefix="session1"):
    """
    将 yaml 里的 control, therapist 和 expected_extractions 的多行文本，
    自动组装成 interaction 循环需要的字典列表。
    适配基准列表（control）比其他列表长的情况。
    """
    control_text = prompts_dict.get(f"{session_prefix}_control", "")
    therapist_text = prompts_dict.get(f"{session_prefix}_therapist", "")
    extraction_text = prompts_dict.get(f"{session_prefix}_expected_extractions", "")
    
    # 用正则去除前面的序号 (如 "1. ")，提取核心文本
    controls = [re.sub(r'^\s*\d+\.\s*', '', line).strip() for line in control_text.strip().split('\n') if line]
    therapists = [re.sub(r'^\s*\d+\.\s*', '', line).strip() for line in therapist_text.strip().split('\n') if line]
    extractions = [re.sub(r'^\s*\d+\.\s*', '', line).strip() for line in extraction_text.strip().split('\n') if line]
    
    playbook = []
    
    # 以 controls 为基准进行遍历
    for i, ctrl in enumerate(controls):
        # 长度防越界处理
        ther = therapists[i] if i < len(therapists) else ""
        ext = extractions[i] if i < len(extractions) else "无"
        
        playbook.append({
            "step_id": i + 1,
            "name": ctrl, 
            "therapist_instruction": ther,
            "expected_extractions": ext  # 动态绑定的抽取目标
        })
        
    return playbook

def _is_stage_match(current_stage_name, stage_label):
    if not isinstance(current_stage_name, str) or not isinstance(stage_label, str):
        return False
    return stage_label in current_stage_name or current_stage_name in stage_label


def _pair_in_whitelist(session_num, step_num, allowed_pairs):
    for pair in allowed_pairs:
        if isinstance(pair, list) and len(pair) == 2:
            if pair[0] == session_num and pair[1] == step_num:
                return True
    return False


def _extract_stage_whitelist(cfg):
    """
    兼容两种白名单写法：
    1) tool_selection.stage_step_whitelist.{stage}: [[session, step], ...]
    2) tool_selection.{stage}: [[session, step], ...]
    """
    whitelist = {}
    if not isinstance(cfg, dict):
        return whitelist

    inner = cfg.get("stage_step_whitelist", {})
    if isinstance(inner, dict):
        for k, v in inner.items():
            if isinstance(v, list):
                whitelist[str(k).strip()] = v

    reserved = {
        "whitelist_enabled",
        "stage_step_whitelist",
        "embedding_enabled",
        "embedding_model_path",
        "embedding_cache_path",
        "stage_weight",
        "reply_weight",
        "topk",
    }
    for k, v in cfg.items():
        if k in reserved:
            continue
        if isinstance(v, list):
            whitelist[str(k).strip()] = v

    return whitelist


def _resolve_whitelist_stage_keys_for_step(whitelist_map, session_num, step_num):
    """
    反向查询：给定 [session_num, step_num]，返回命中的白名单 stage key 列表。
    """
    keys = []
    if not isinstance(whitelist_map, dict):
        return keys
    for stage_key, allowed_pairs in whitelist_map.items():
        if not isinstance(allowed_pairs, list):
            continue
        if _pair_in_whitelist(session_num, step_num, allowed_pairs):
            keys.append(str(stage_key).strip())
    return keys


def _resolve_embed_device(device_pref="auto"):
    pref = str(device_pref or "auto").strip().lower()
    if pref in {"cuda", "cpu"}:
        if pref == "cuda":
            try:
                import torch
                if torch.cuda.is_available():
                    return "cuda"
            except Exception:
                pass
            return "cpu"
        return "cpu"
    # auto
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _lazy_load_embed_model(model_path, device_pref="auto"):
    global _EMBED_MODEL, _EMBED_MODEL_PATH, _EMBED_MODEL_DEVICE, _EMBED_DISABLED_REASON
    resolved_device = _resolve_embed_device(device_pref)
    if _EMBED_MODEL is not None and _EMBED_MODEL_PATH == model_path and _EMBED_MODEL_DEVICE == resolved_device:
        return _EMBED_MODEL
    if _EMBED_DISABLED_REASON is not None:
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        _EMBED_DISABLED_REASON = f"missing_sentence_transformers: {e}"
        return None
    try:
        _EMBED_MODEL = SentenceTransformer(model_path, device=resolved_device)
        _EMBED_MODEL_PATH = model_path
        _EMBED_MODEL_DEVICE = resolved_device
        print(f"[提示] BGE 模型加载成功: device={resolved_device}, path={model_path}")
        return _EMBED_MODEL
    except Exception as e:
        _EMBED_DISABLED_REASON = f"load_model_failed: {e}"
        return None


def _default_embed_cache_path(model_path):
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cache_dir = os.path.join(base_dir, "data", "cache")
    os.makedirs(cache_dir, exist_ok=True)
    model_hash = hashlib.sha1((model_path or "unknown_model").encode("utf-8")).hexdigest()[:12]
    return os.path.join(cache_dir, f"embedding_cache_{model_hash}.json")


def _get_embed_cache_path(model_path, cfg):
    custom = cfg.get("embedding_cache_path", "") if isinstance(cfg, dict) else ""
    if isinstance(custom, str) and custom.strip():
        cache_path = custom.strip()
        if os.path.dirname(cache_path):
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        return cache_path
    return _default_embed_cache_path(model_path)


def _load_persistent_embed_cache(cache_path):
    global _EMBED_CACHE, _STATIC_EMBED_KEYS
    if not cache_path or not os.path.exists(cache_path):
        return 0
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return 0
        loaded = 0
        for k, v in data.items():
            if isinstance(k, str) and isinstance(v, list):
                _EMBED_CACHE[k] = v
                _STATIC_EMBED_KEYS.add(k)
                loaded += 1
        return loaded
    except Exception:
        return 0


def _save_persistent_embed_cache(cache_path):
    if not cache_path:
        return 0
    data = {}
    for k in _STATIC_EMBED_KEYS:
        v = _EMBED_CACHE.get(k)
        if isinstance(v, list):
            data[k] = v
    if not data:
        return 0
    cache_dir = os.path.dirname(cache_path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    # 并发场景下使用唯一临时文件，避免多个进程争用同一个 .tmp 路径
    fd, tmp_path = tempfile.mkstemp(
        prefix=f"{os.path.basename(cache_path)}.",
        suffix=".tmp",
        dir=cache_dir or None,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp_path, cache_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    return len(data)


def _ensure_embed_cache_loaded(model_path, cfg):
    global _EMBED_CACHE_LOADED_PATH
    cache_path = _get_embed_cache_path(model_path, cfg)
    if _EMBED_CACHE_LOADED_PATH == cache_path:
        return cache_path
    loaded_cnt = _load_persistent_embed_cache(cache_path)
    _EMBED_CACHE_LOADED_PATH = cache_path
    if loaded_cnt > 0:
        print(f"[提示] 已加载嵌入缓存 {loaded_cnt} 条: {cache_path}")
    return cache_path


def _text_key(model_path, text):
    norm_text = (text or "").strip()
    return f"{model_path}::{hashlib.sha1(norm_text.encode('utf-8')).hexdigest()}"


def _embed_text(text, model_path, embed_device="auto", mark_static=False):
    model = _lazy_load_embed_model(model_path, device_pref=embed_device)
    if model is None:
        return None
    key = _text_key(model_path, text)
    if key in _EMBED_CACHE:
        if mark_static:
            _STATIC_EMBED_KEYS.add(key)
        return _EMBED_CACHE[key]
    vec = model.encode([text or ""], normalize_embeddings=True)[0]
    vec_list = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    _EMBED_CACHE[key] = vec_list
    if mark_static:
        _STATIC_EMBED_KEYS.add(key)
    return vec_list


def _cosine_similarity(v1, v2):
    if v1 is None or v2 is None:
        return None
    # normalize_embeddings=True 后可近似直接点积
    if hasattr(v1, "__matmul__"):
        try:
            return float(v1 @ v2)
        except Exception:
            pass
    if isinstance(v1, list) and isinstance(v2, list) and len(v1) == len(v2):
        return float(sum(a * b for a, b in zip(v1, v2)))
    return None


def _simple_token_score(query, text):
    q = set([x for x in re.split(r"[，。；、：:,.!?！？\s（）()\\-]+", query or "") if x])
    t = set([x for x in re.split(r"[，。；、：:,.!?！？\s（）()\\-]+", text or "") if x])
    if not q or not t:
        return 0.0
    inter = len(q & t)
    return inter / (math.sqrt(len(q) * len(t)) + 1e-9)


def load_homework_activity_library(activity_csv_path=DEFAULT_HOMEWORK_ACTIVITY_PATH):
    global _HOMEWORK_ACTIVITY_CACHE
    cache_key = os.path.abspath(activity_csv_path) if activity_csv_path else DEFAULT_HOMEWORK_ACTIVITY_PATH
    if cache_key in _HOMEWORK_ACTIVITY_CACHE:
        return _HOMEWORK_ACTIVITY_CACHE[cache_key]

    rows = []
    if not activity_csv_path or not os.path.exists(activity_csv_path):
        _HOMEWORK_ACTIVITY_CACHE[cache_key] = rows
        return rows

    with open(activity_csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not isinstance(row, dict):
                continue
            raw_id = str(row.get("ID", "")).strip()
            raw_ac = str(
                row.get("AC:0=运动:1=工作与教育:2=休闲:3=日常生活:4=实用:5=社交", "")
            ).strip()
            raw_activity = str(row.get("活动", "")).strip()
            raw_difficulty = str(row.get("难度等级", "")).strip()
            if not raw_activity:
                continue
            ac_label = HOMEWORK_AC_LABELS.get(raw_ac, raw_ac or "未分类")
            difficulty_label = HOMEWORK_DIFFICULTY_LABELS.get(raw_difficulty, raw_difficulty or "未标注")
            doc_text = (
                f"活动类别：{ac_label}\n"
                f"活动名称：{raw_activity}\n"
                f"难度等级：{difficulty_label}"
            )
            rows.append({
                "id": raw_id or str(len(rows)),
                "ac_code": raw_ac,
                "ac_label": ac_label,
                "activity": raw_activity,
                "difficulty_code": raw_difficulty,
                "difficulty_label": difficulty_label,
                "doc_text": doc_text,
            })
    _HOMEWORK_ACTIVITY_CACHE[cache_key] = rows
    return rows


def build_homework_query_text(current_state_ccd, latest_client_reply=""):
    state = current_state_ccd if isinstance(current_state_ccd, dict) else {}
    fields = []
    for key in ["具体讨论问题", "具体情境", "自动思维", "中间信念", "核心信念"]:
        value = state.get(key, "")
        text = str(value).strip() if value is not None else ""
        if text:
            fields.append(f"{key}：{text}")
    latest_reply = str(latest_client_reply or "").strip()
    if latest_reply:
        fields.append(f"最近来访者回复：{latest_reply}")
    return "\n".join(fields).strip()


def _format_homework_candidate(candidate):
    if not isinstance(candidate, dict):
        return ""
    return (
        f"- 活动类别：{candidate.get('ac_label', '未分类')}\n"
        f"  活动名称：{candidate.get('activity', '')}\n"
        f"  难度等级：{candidate.get('difficulty_label', '未标注')}"
    )


def format_homework_candidates_for_prompt(candidates):
    if not isinstance(candidates, list) or not candidates:
        return "无"
    blocks = []
    for idx, candidate in enumerate(candidates, start=1):
        block = _format_homework_candidate(candidate)
        if block:
            blocks.append(f"候选作业{idx}：\n{block}")
    return "\n\n".join(blocks) if blocks else "无"


def fill_named_placeholders(template, values):
    if not isinstance(template, str):
        return ""
    rendered = template
    for key, value in (values or {}).items():
        rendered = rendered.replace(f"{{{key}}}", str(value))
    return rendered


def retrieve_homework_candidates_rag(current_state_ccd, latest_client_reply="", homework_selection_cfg=None):
    cfg = homework_selection_cfg or {}
    topk = max(1, int(cfg.get("topk", 3)))
    library_path = cfg.get("activity_csv_path") or DEFAULT_HOMEWORK_ACTIVITY_PATH
    candidates = load_homework_activity_library(library_path)
    if not candidates:
        return []

    state = current_state_ccd if isinstance(current_state_ccd, dict) else {}
    problem_text = str(state.get("具体讨论问题", "") or "").strip()
    situation_text = str(state.get("具体情境", "") or "").strip()
    cognitive_text = "；".join(
        [
            str(state.get("自动思维", "") or "").strip(),
            str(state.get("中间信念", "") or "").strip(),
            str(state.get("核心信念", "") or "").strip(),
        ]
    ).strip("； ")
    reply_text = str(latest_client_reply or "").strip()
    query_text = build_homework_query_text(current_state_ccd, latest_client_reply)
    if not query_text:
        return candidates[:topk]

    model_path = cfg.get("embedding_model_path", "")
    embed_device = cfg.get("embedding_device", "auto")
    embedding_enabled = bool(cfg.get("embedding_enabled", False)) and isinstance(model_path, str) and len(model_path) > 0
    problem_weight = float(cfg.get("problem_weight", 0.45))
    situation_weight = float(cfg.get("situation_weight", 0.30))
    reply_weight = float(cfg.get("reply_weight", 0.25))
    cognitive_weight = float(cfg.get("cognitive_weight", 0.0))

    ranked = []
    if embedding_enabled:
        _ensure_embed_cache_loaded(model_path, cfg)
        problem_vec = _embed_text(problem_text, model_path, embed_device=embed_device, mark_static=False) if problem_text else None
        situation_vec = _embed_text(situation_text, model_path, embed_device=embed_device, mark_static=False) if situation_text else None
        cognitive_vec = _embed_text(cognitive_text, model_path, embed_device=embed_device, mark_static=False) if cognitive_text else None
        reply_vec = _embed_text(reply_text, model_path, embed_device=embed_device, mark_static=False) if reply_text else None
        if problem_vec is not None or situation_vec is not None or cognitive_vec is not None or reply_vec is not None:
            for item in candidates:
                doc_text = item.get("doc_text", "")
                doc_vec = _embed_text(doc_text, model_path, embed_device=embed_device, mark_static=True)
                score = 0.0
                if problem_vec is not None:
                    score += problem_weight * ((_cosine_similarity(problem_vec, doc_vec)) or 0.0)
                if situation_vec is not None:
                    score += situation_weight * ((_cosine_similarity(situation_vec, doc_vec)) or 0.0)
                if cognitive_vec is not None:
                    score += cognitive_weight * ((_cosine_similarity(cognitive_vec, doc_vec)) or 0.0)
                if reply_vec is not None:
                    score += reply_weight * ((_cosine_similarity(reply_vec, doc_vec)) or 0.0)
                ranked.append((score, item))
        else:
            for item in candidates:
                ranked.append((_simple_token_score(query_text, item.get("doc_text", "")), item))
    else:
        for item in candidates:
            ranked.append((_simple_token_score(query_text, item.get("doc_text", "")), item))

    ranked.sort(key=lambda x: x[0], reverse=True)
    output = []
    for score, item in ranked[:topk]:
        output.append({
            "id": item.get("id", ""),
            "ac_label": item.get("ac_label", "未分类"),
            "activity": item.get("activity", ""),
            "difficulty_label": item.get("difficulty_label", "未标注"),
            "score": round(float(score), 4),
        })
    return output


def precompute_homework_embeddings(homework_selection_cfg=None):
    cfg = homework_selection_cfg or {}
    model_path = cfg.get("embedding_model_path", "")
    embed_device = cfg.get("embedding_device", "auto")
    embedding_enabled = bool(cfg.get("embedding_enabled", False)) and isinstance(model_path, str) and len(model_path) > 0
    if not embedding_enabled:
        return

    library_path = cfg.get("activity_csv_path") or DEFAULT_HOMEWORK_ACTIVITY_PATH
    candidates = load_homework_activity_library(library_path)
    if not candidates:
        return

    cache_path = _ensure_embed_cache_loaded(model_path, cfg)
    model = _lazy_load_embed_model(model_path, device_pref=embed_device)
    if model is None:
        print(f"[提示] Homework BGE 预编码跳过：{_EMBED_DISABLED_REASON}")
        return

    item_count = 0
    for item in candidates:
        doc_text = item.get("doc_text", "")
        if doc_text:
            _embed_text(doc_text, model_path, embed_device=embed_device, mark_static=True)
            item_count += 1

    saved_cnt = _save_persistent_embed_cache(cache_path)
    print(f"[提示] Homework 嵌入缓存已写入 {saved_cnt} 条: {cache_path}")
    print(f"[提示] Homework BGE 预编码完成：活动候选 {item_count} 条")


def build_reference_homework(current_state_ccd, latest_client_reply, prompts, homework_selection_cfg=None):
    cfg = homework_selection_cfg or {}
    if not bool(cfg.get("enabled", False)):
        return "", [], "", "", {}

    candidates = retrieve_homework_candidates_rag(
        current_state_ccd=current_state_ccd,
        latest_client_reply=latest_client_reply,
        homework_selection_cfg=cfg
    )
    if not candidates:
        fallback_data = {"reference_homework": "暂不提供额外参考作业"}
        return "暂不提供额外参考作业", [], "", "", fallback_data

    cache_payload = {
        "state": current_state_ccd or {},
        "latest_client_reply": latest_client_reply or "",
        "candidates": [
            {
                "id": c.get("id", ""),
                "ac_label": c.get("ac_label", ""),
                "activity": c.get("activity", ""),
                "difficulty_label": c.get("difficulty_label", ""),
            }
            for c in candidates
        ],
    }
    cache_key = hashlib.sha1(
        json.dumps(cache_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if cache_key in _REFERENCE_HOMEWORK_CACHE:
        cached_reference = _REFERENCE_HOMEWORK_CACHE[cache_key]
        cached_data = {"reference_homework": cached_reference, "cached": True}
        return cached_reference, candidates, "", "", cached_data

    prompt_template = ""
    if isinstance(prompts, dict):
        prompt_template = prompts.get("homework_agent_prompt", "")
    if not prompt_template:
        prompt_template = (
            "你是 CBT 家庭作业生成器。请基于当前来访者状态和候选作业，"
            "选择最合适的一项并细化成可直接给治疗师参考的一段作业描述。\n"
            "当前状态：{current_state_ccd}\n"
            "候选作业：{candidate_homeworks}\n"
            "只输出 JSON：\n"
            '{{"reference_homework":"包含具体活动、频率或次数、降阶方案、需要记录的内容"}}'
        )
    homework_prompt = fill_named_placeholders(
        prompt_template,
        {
            "current_state_ccd": json.dumps(current_state_ccd or {}, ensure_ascii=False),
            "candidate_homeworks": format_homework_candidates_for_prompt(candidates),
        }
    )
    homework_raw = call_llm(homework_prompt, agent_name="homework")
    homework_data = parse_json_safe(homework_raw)
    reference_homework = homework_data.get("reference_homework", "")
    if not isinstance(reference_homework, str) or not reference_homework.strip():
        fallback = candidates[0]
        reference_homework = (
            f"可先尝试一个{fallback.get('difficulty_label', '低')}难度的{fallback.get('ac_label', '活动')}练习："
            f"{fallback.get('activity', '')}。建议本周先做1次；如果觉得难，可以把动作再缩小一点，"
            f"并在完成前后记录自己的想法和情绪变化。"
        )
        if not isinstance(homework_data, dict):
            homework_data = {}
        homework_data["reference_homework"] = reference_homework
    reference_homework = reference_homework.strip()
    _REFERENCE_HOMEWORK_CACHE[cache_key] = reference_homework
    return reference_homework, candidates, homework_prompt, homework_raw, homework_data


def retrieve_available_tools_rag(
    current_stage_name,
    tool_library,
    current_stage_instruction="",
    latest_client_reply="",
    session_num=None,
    step_num=None,
    tool_selection_cfg=None
):
    """
    工具筛选策略：
    1) 若白名单开启：先按 [session_num, step_num] 反查白名单 stage key
       再从工具库中筛选 applicable_stages 命中该 key 的工具
    2) 若白名单未开启：按 current_stage_name 与 applicable_stages 做常规匹配
    3) BGE 相似度排序（不可用时回退关键词打分）
    """
    cfg = tool_selection_cfg or {}
    topk = int(cfg.get("topk", 5))
    whitelist = _extract_stage_whitelist(cfg)
    whitelist_enabled = bool(cfg.get("whitelist_enabled", False))

    whitelist_stage_keys = None
    if whitelist_enabled and session_num is not None and step_num is not None:
        whitelist_stage_keys = _resolve_whitelist_stage_keys_for_step(
            whitelist_map=whitelist,
            session_num=session_num,
            step_num=step_num
        )
        if not whitelist_stage_keys:
            return []

    candidates = []
    for tool in tool_library:
        if not isinstance(tool, dict):
            continue
        stages = tool.get("applicable_stages", [])
        if not isinstance(stages, list):
            continue

        if whitelist_stage_keys is not None:
            # 白名单路径：applicable_stages 命中反查得到的 stage key
            hit = any(
                _is_stage_match(tool_stage, key) or _is_stage_match(key, tool_stage)
                for tool_stage in stages
                for key in whitelist_stage_keys
            )
            if hit:
                candidates.append(tool)
        else:
            # 常规路径：按当前阶段名匹配
            if any(_is_stage_match(current_stage_name, stage) for stage in stages):
                candidates.append(tool)

    if not candidates:
        return []

    stage_query_text = f"当前阶段目标：{current_stage_name}\n阶段指令：{current_stage_instruction}"
    client_query_text = f"来访者最新回复：{latest_client_reply}"
    model_path = cfg.get("embedding_model_path", "")
    embed_device = cfg.get("embedding_device", "auto")
    embedding_enabled = bool(cfg.get("embedding_enabled", False)) and isinstance(model_path, str) and len(model_path) > 0
    stage_weight = float(cfg.get("stage_weight", 0.6))
    reply_weight = float(cfg.get("reply_weight", 0.4))

    ranked = []
    if embedding_enabled:
        _ensure_embed_cache_loaded(model_path, cfg)
        stage_vec = _embed_text(stage_query_text, model_path, embed_device=embed_device, mark_static=True)
        client_vec = _embed_text(client_query_text, model_path, embed_device=embed_device, mark_static=False)
        if stage_vec is not None:
            for tool in candidates:
                desc = tool.get("description_and_trigger", "")
                tool_vec = _embed_text(desc, model_path, embed_device=embed_device, mark_static=True)
                sim_stage = _cosine_similarity(stage_vec, tool_vec)
                sim_reply = _cosine_similarity(client_vec, tool_vec) if client_vec is not None else None
                sim_stage = sim_stage if sim_stage is not None else 0.0
                sim_reply = sim_reply if sim_reply is not None else 0.0
                sim = stage_weight * sim_stage + reply_weight * sim_reply
                ranked.append((sim, tool))
            ranked.sort(key=lambda x: x[0], reverse=True)
        else:
            # 模型不可用时自动回退
            for tool in candidates:
                desc = tool.get("description_and_trigger", "")
                query_text = f"{stage_query_text}\n{client_query_text}"
                ranked.append((_simple_token_score(query_text, desc), tool))
            ranked.sort(key=lambda x: x[0], reverse=True)
    else:
        query_text = f"{stage_query_text}\n{client_query_text}"
        for tool in candidates:
            desc = tool.get("description_and_trigger", "")
            ranked.append((_simple_token_score(query_text, desc), tool))
        ranked.sort(key=lambda x: x[0], reverse=True)

    output = []
    for score, tool in ranked[:topk]:
        output.append({
            "id": tool.get("tool_id", ""),
            "desc": tool.get("description_and_trigger", ""),
            "score": round(float(score), 4)
        })
    return output


def precompute_tool_and_stage_embeddings(tool_library, session_playbook, tool_selection_cfg=None):
    """
    预编码 description_and_trigger 与当前会谈阶段目标文本，减少运行时首轮延迟。
    若嵌入模型不可用则自动跳过。
    """
    cfg = tool_selection_cfg or {}
    model_path = cfg.get("embedding_model_path", "")
    embed_device = cfg.get("embedding_device", "auto")
    embedding_enabled = bool(cfg.get("embedding_enabled", False)) and isinstance(model_path, str) and len(model_path) > 0
    if not embedding_enabled:
        return

    cache_path = _ensure_embed_cache_loaded(model_path, cfg)
    model = _lazy_load_embed_model(model_path, device_pref=embed_device)
    if model is None:
        print(f"[提示] BGE 预编码跳过：{_EMBED_DISABLED_REASON}")
        return

    tool_count = 0
    for tool in tool_library:
        if not isinstance(tool, dict):
            continue
        desc = tool.get("description_and_trigger", "")
        if desc:
            _embed_text(desc, model_path, embed_device=embed_device, mark_static=True)
            tool_count += 1

    stage_count = 0
    for stage in session_playbook:
        if not isinstance(stage, dict):
            continue
        stage_goal = stage.get("name", "")
        stage_instr = stage.get("therapist_instruction", "")
        stage_text = f"当前阶段目标：{stage_goal}\n阶段指令：{stage_instr}"
        _embed_text(stage_text, model_path, embed_device=embed_device, mark_static=True)
        stage_count += 1

    saved_cnt = _save_persistent_embed_cache(cache_path)
    print(f"[提示] 嵌入缓存已写入 {saved_cnt} 条: {cache_path}")
    print(f"[提示] BGE 预编码完成：工具 {tool_count} 条，阶段目标 {stage_count} 条")

def call_llm(prompt, role_system_prompt="", agent_name=None, image_path=""):
    """
    统一的 LLM 调用接口 (这里作为骨架封装)
    """
    agent_key = str(agent_name or "").strip().lower()
    if LLM_BACKEND == "local_router" and agent_key in {"therapist", "strategy", "tool", "homework"}:
        try:
            return get_local_text_agent().call(agent_key, prompt, image_path=image_path)
        except Exception as e:
            print(f"[错误] 本地 LLM 调用失败(agent={agent_key}): {e}")
            return "{}"

    if client is None:
        print("[错误] 缺少 OPENAI_API_KEY，无法调用 LLM。")
        return "{}"

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model=CURRENT_MODEL,
            # extra_body={"enable_thinking": False},
            # stream=False
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        print(f"[错误] LLM API 调用失败: {e}")
        # 如果 API 报错（如超时、网络异常），返回兜底结构，防止后面的 JSON/XML 解析直接崩溃中断循环
        return "{}"

def parse_xml_client(llm_output):
    """解析来访者输出的 XML 标签"""
    if llm_output is None:
        llm_output = ""
    if not isinstance(llm_output, str):
        llm_output = str(llm_output)

    # 标准匹配：<res>...</res>
    res_match = re.search(r'<res>(.*?)</res>', llm_output, re.DOTALL | re.IGNORECASE)
    emo_match = re.search(r'<emo>(.*?)</emo>', llm_output, re.DOTALL)
    act_match = re.search(r'<act>(.*?)</act>', llm_output, re.DOTALL)

    res_text = ""
    if res_match:
        res_text = res_match.group(1).strip()
    else:
        # 保底1：兼容模型漏掉 </res> 的情况，截取 <res> 后全部内容
        open_res_match = re.search(r'<res>(.*)$', llm_output, re.DOTALL | re.IGNORECASE)
        if open_res_match:
            res_text = open_res_match.group(1).strip()
        else:
            # 保底2：无 <res> 标签时，去掉 <think> 块和其余 XML 标签，回收可见文本
            cleaned = re.sub(r"<think>.*?</think>", "", llm_output, flags=re.DOTALL | re.IGNORECASE).strip()
            cleaned = re.sub(r"</?[a-zA-Z_][^>]*>", "", cleaned).strip()
            res_text = cleaned

    return {
        "res": res_text,
        "emo": emo_match.group(1).strip() if emo_match else "neutral",
        "act": act_match.group(1).strip() if act_match else ""
    }

def parse_json_safe(llm_output):
    """安全地从 LLM 输出中提取并解析 JSON (应对 Markdown 格式包裹)"""
    if llm_output is None:
        return {}
    if not isinstance(llm_output, str):
        llm_output = str(llm_output)

    try:
        # 尝试直接解析
        return json.loads(llm_output)
    except json.JSONDecodeError:
        pass

    # 1) 兼容 <think>...</think> + JSON 的格式
    cleaned = re.sub(r"<think>.*?</think>", "", llm_output, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned:
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

    # 2) 兼容 ```json ... ``` 代码块
    json_match = re.search(r"```json(.*?)```", llm_output, re.DOTALL | re.IGNORECASE)
    if json_match:
        try:
            return json.loads(json_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3) 兜底：提取文本中的第一个 JSON 对象（匹配最外层花括号）
    starts = [m.start() for m in re.finditer(r"\{", llm_output)]
    for s in starts:
        depth = 0
        for i in range(s, len(llm_output)):
            ch = llm_output[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = llm_output[s:i + 1].strip()
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    # 解析失败的兜底返回
    return {}

def format_dialogue(history_list, max_turns=None):
    """将对话历史列表格式化为 Prompt 字符串；max_turns<=0 或 None 表示不截断。"""
    if not isinstance(history_list, list):
        return ""
    if isinstance(max_turns, int) and max_turns > 0:
        recent_history = history_list[-max_turns:]
    else:
        recent_history = history_list
    formatted_str = ""
    for turn in recent_history:
        formatted_str += f"{turn['role']}: {turn['content']}\n"
    return formatted_str.strip()

def get_tool_detail(tool_id, tool_library):
    """根据 ID 从工具库中获取工具详情"""
    if not tool_id or tool_id == "null":
        return None
    for tool in tool_library:
        if tool["tool_id"] == str(tool_id):
            return tool
    return None
