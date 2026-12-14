"""Rebuild diagnostic candidates from held-out rollouts without archived scores."""
import json
import re

import yaml
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "data/DMTCorpus/eval/rollouts/model_comparison"
TRACES = PROJECT / "data/DMTCorpus/eval/multimodal/trajectories"

VIS_POS = {'happiness'}
VIS_NEG = {'sadness', 'fear', 'anger', 'disgust'}
VIS_NEU = {'neutral', 'surprise'}

POS_WORDS = [
    'good', 'better', 'great', 'happy', 'glad', 'relieved', 'hopeful', 'proud', 'encouraged',
    'progress', 'improve', 'improved', 'capable', 'confident', 'calm', 'okay', 'fine', 'alright',
    'not as bad', 'can keep going', 'small step', 'tiny improvements', 'worth trying', 'smile',
]
NEG_WORDS = [
    'stuck', 'useless', 'waste', 'wasting', 'not good enough', 'nothing i do matters', 'hard',
    'difficult', 'failing', 'fail', 'failed', 'failure', 'avoid', 'afraid', 'scared', 'fear',
    'worried', 'worry', 'anxious', 'anxiety', 'nervous', 'panic', 'sad', 'angry', 'mad',
    'frustrated', 'hate', 'hopeless', 'overwhelmed', 'tired', 'draining', 'exhausted', 'guilty',
    'ashamed', 'lonely', 'alone', 'don’t understand', "don't understand", 'fight', 'silence',
    'not worth', 'can’t', "can't", 'cannot', 'no matter what', 'outside of me', 'completely okay',
]
DENIAL_PATTERNS = [
    r"\bi'?m fine\b", r"\bi am fine\b", r"\bi'?m okay\b", r"\bi am okay\b", r"\bnot angry\b",
    r"\bnot upset\b", r"\bnothing wrong\b", r"\bit'?s fine\b", r"\bi guess\b", r"\bmaybe\b",
    r"\bnot really\b", r"\bkind of\b", r"\ba little\b",
]


def parse_visual_emo(s):
    m = re.search(r'情绪\s*[:：]\s*([^,，\s]+)', s or '')
    return (m.group(1).strip().lower() if m else '')


def score_text(text):
    t = (text or '').lower()
    pos_hits = [w for w in POS_WORDS if w in t]
    neg_hits = [w for w in NEG_WORDS if w in t]
    denial_hits = [p for p in DENIAL_PATTERNS if re.search(p, t)]
    if len(neg_hits) > len(pos_hits):
        polarity = 'negative'
    elif len(pos_hits) > len(neg_hits):
        polarity = 'positive'
    else:
        polarity = 'mixed_or_neutral'
    return polarity, pos_hits, neg_hits, denial_hits


def classify(visual_emo, polarity, pos_hits, neg_hits, denial_hits):
    reasons = []
    score = 0
    if visual_emo in VIS_POS and polarity == 'negative':
        score += 3
        reasons.append('positive visual cue with negative verbal content')
    if visual_emo in VIS_NEG and polarity == 'positive':
        score += 3
        reasons.append('negative visual cue with positive verbal content')
    if visual_emo in VIS_NEG and denial_hits:
        score += 2
        reasons.append('negative visual cue with verbal minimization/denial')
    if visual_emo in VIS_POS and neg_hits and pos_hits:
        score += 1
        reasons.append('positive visual cue with mixed verbal content containing distress')
    if visual_emo in VIS_NEU and polarity in {'positive', 'negative'}:
        score += 1
        reasons.append('neutral/surprise visual cue with emotionally loaded text')
    if score >= 3:
        conf = 'high'
    elif score >= 2:
        conf = 'medium'
    elif score >= 1:
        conf = 'low'
    else:
        conf = 'none'
    return score, conf, reasons


def iter_sessions():
    for model_dir in [ROOT / 'cs_llava', ROOT / 'mirror']:
        if not model_dir.exists():
            continue
        model = 'm2cosc' if model_dir.name == 'cs_llava' else model_dir.name
        for path in sorted(model_dir.glob('*/*/session*.json')):
            try:
                data = json.load(open(path, encoding='utf-8'))
            except Exception:
                continue
            parts = path.relative_to(model_dir).parts
            style, client = parts[0], parts[1]
            session = path.stem.replace('session', '')
            yield model, style, client, session, path, data


def baseline_candidates():
    rows = []
    for model, style, client, session, path, data in iter_sessions():
        for idx, item in enumerate(data):
            if item.get('role') != 'user':
                continue
            visual = item.get('patient_emotion_action', '')
            visual_emo = parse_visual_emo(visual)
            text = item.get('content', '')
            polarity, pos_hits, neg_hits, denial_hits = score_text(text)
            score, conf, reasons = classify(visual_emo, polarity, pos_hits, neg_hits, denial_hits)
            if conf == 'none':
                continue
            prev_assistant = ''
            next_assistant = ''
            if idx > 0 and data[idx-1].get('role') == 'assistant':
                prev_assistant = data[idx-1].get('content', '')
            if idx + 1 < len(data) and data[idx+1].get('role') == 'assistant':
                next_assistant = data[idx+1].get('content', '')
            rows.append({
                'model': model,
                'style': int(style),
                'client': int(client),
                'session': int(session),
                'turn_index': idx,
                'turn_pair': idx // 2 + 1,
                'confidence': conf,
                'score': score,
                'visual_emotion': visual_emo,
                'text_polarity': polarity,
                'visual_cue': visual,
                'client_text': text,
                'previous_therapist': prev_assistant,
                'next_therapist': next_assistant,
                'positive_hits': pos_hits,
                'negative_hits': neg_hits,
                'denial_hits': denial_hits,
                'reasons': reasons,
                'path': path.relative_to(PROJECT).as_posix(),
            })
    rows.sort(key=lambda x: (x['confidence'] != 'high', -x['score'], x['model'], x['style'], x['client'], x['session'], x['turn_index']))
    return rows


def dmt_candidates():
    rows = []
    config = yaml.safe_load((PROJECT / "framework/multimodal/config.yaml").read_text(encoding="utf-8"))
    for path in sorted(TRACES.glob("*/*/session*.jsonl")):
        style, client, filename = path.relative_to(TRACES).parts
        session = int(path.stem.removeprefix("session"))
        phases = config["stage_constraints"][path.stem]
        turns = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_turn = {int(t["turn_num"]): t for t in turns}
        for t in turns:
            c = t["client"]
            inc = c.get("incongruence") or {}
            if not inc.get("triggered"):
                continue
            n = int(t["turn_num"])
            following = by_turn.get(n + 1, {})
            # The process log records the stage after the strategy step.
            step = int(t["stage_index_1based"])
            phase = next((name for name in ("early", "mid", "late")
                          if phases[name][0] <= step <= phases[name][1]), "unknown")
            dialogue = ROOT / "dmt_cbt_multimodal" / style / client / Path(filename).with_suffix(".json")
            rows.append({
                "style": int(style), "client": int(client), "session": session, "turn_num": n,
                "phase": phase,
                "stage_name": t.get("advanced_from_stage_name") or t.get("stage_name", ""),
                "therapist_before": t["therapist"]["text"], "client_text": c["text"],
                "raw_emo": inc.get("raw_emo", ""), "chosen_emo": inc.get("chosen_emo") or c.get("emo", ""),
                "chosen_act": inc.get("chosen_act") or c.get("act", ""),
                "client_emo_final": c.get("emo", ""), "client_act_final": c.get("act", ""),
                "strength": inc.get("strength", ""), "type": inc.get("type", ""), "p_used": inc.get("p_used", ""),
                "therapist_after": following.get("therapist", {}).get("text", ""),
                "next_stage": following.get("advanced_from_stage_name") or following.get("stage_name", ""),
                "path": dialogue.relative_to(PROJECT).as_posix(),
            })
    return sorted(rows, key=lambda x: (x["style"], x["client"], x["session"], x["turn_num"]))
