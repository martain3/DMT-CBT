"""Offline checks for the published DMTCorpus subset and comparison rollouts."""
import csv
import json
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORPUS = DATA / "DMTCorpus"
ARCHIVE = CORPUS / "eval/rollouts"
TRAIN = set(range(1, 31))
HELD_OUT = set(range(121, 131))
STYLES = set(range(6))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def require(condition, info):
    if not condition:
        raise ValueError(f"Release check failed for {info}")


def key(path):
    return int(path.parent.parent.name), int(path.parent.name), int(path.stem[7:])


def check_pair(dialogue, trajectory, status="complete"):
    messages, turns = read(dialogue), rows(trajectory)
    _, case, session = key(dialogue)
    require(turns and all((int(t["client_id"]), int(t["session_num"])) == (case, session)
                          for t in turns), trajectory)
    if status == "complete":
        require(len(messages) == 2 * len(turns), dialogue)
        for i, turn in enumerate(turns):
            for j, (role, field) in enumerate([("assistant", "therapist"), ("user", "client")]):
                msg = messages[2 * i + j]
                require(msg["role"] == role and msg["content"].strip() == turn[field]["text"].strip(),
                        f"{dialogue} turn {i + 1}")
    else:
        require(status in {"partial_unaligned", "unaligned"} and len(messages) != 2 * len(turns), dialogue)
    return len(messages), len(turns)


def main():
    m = read(CORPUS / "manifest.json")
    methods = read(ARCHIVE / "manifest.json")
    require(set(m["splits"]) == {"train", "eval"}, "splits")
    require(m["styles"] == methods["styles"] and [x["id"] for x in m["styles"]] == list(range(6)), "styles")
    for cfg in ["framework/config.yaml", "framework/multimodal/config.yaml"]:
        labels = yaml.safe_load((ROOT / cfg).read_text(encoding="utf-8"))["style_list"]
        require([s.split("：")[0] for s in labels] == [x["zh"] for x in m["styles"]], cfg)
    for name in ["clients_profile", "clients_ccd"]:
        ids = [int(x["client_id"]) for x in read(DATA / "Client_Case" / (name + ".json"))]
        require(ids == sorted(TRAIN | HELD_OUT), name)
    for split, cases, styles, count, gaps in [
        ("train", TRAIN, STYLES, 1012, 10),
        ("eval", HELD_OUT, STYLES, 360, 3),
    ]:
        spec = m["splits"][split]
        entries = spec["sessions"]
        require(spec["style_ids"] == sorted(styles) and spec["case_count"] == len(cases), split)
        require(spec["trajectory_count"] == len(cases) * len(styles), split)
        expected = {(s, c, n) for s in styles for c in cases for n in range(1, 7)}
        keys = {(e["style_id"], e["case_id"], e["session"]) for e in entries}
        require(keys <= expected and len(keys) == len(entries) == count == spec["session_count"], split)
        require(spec["case_ids"] == sorted(cases) and {k[:2] for k in keys} == {k[:2] for k in expected}, split)
        for field, folder, suffix in [("dialogue", "dialogues", "json"), ("trajectory", "trajectories", "jsonl"),
                                      ("continuity", "continuity", "jsonl")]:
            if field == "continuity" and split == "train":
                continue
            actual = set((CORPUS / split / folder).rglob("*." + suffix))
            require(actual == {CORPUS / e[field] for e in entries}, (split, folder))
        for e in entries:
            dialogue, trajectory = CORPUS / e["dialogue"], CORPUS / e["trajectory"]
            require(key(dialogue) == key(trajectory) == (e["style_id"], e["case_id"], e["session"]), dialogue)
            require(check_pair(dialogue, trajectory, e["trajectory_status"]) ==
                    (e["dialogue_message_count"], e["trajectory_turn_count"]), trajectory)
            if split == "eval":
                state, = rows(CORPUS / e["continuity"])
                require(tuple(int(state[k]) for k in ("style_id", "client_id", "session_num")) == key(dialogue),
                        e["continuity"])
        incomplete = sum(e["trajectory_status"] != "complete" for e in entries)
        require(incomplete == gaps, split)
        print(f"{split}: {len(cases)} cases, style IDs {sorted(styles)}, {len(keys)} sessions, {incomplete} flagged")
    external_keys = {(x["style_id"], x["case_id"], x["session"]) for x in m["splits"]["eval"]["sessions"]}
    for f in (ROOT / "evaluation").rglob("*"):
        if f.is_file() and "__pycache__" not in f.parts:
            require(f.suffix in {".py", ".yaml", ".md"}, f)
    for group in ["model_comparison", "ablation"]:
        require(set(methods[group]) == {p.name for p in (ARCHIVE / group).iterdir() if p.is_dir()}, group)
        for method, meta in methods[group].items():
            root = ARCHIVE / group / method
            files = sorted(root.rglob("*.json"))
            require({key(f)[1] for f in files} == HELD_OUT and len(files) == meta["sessions"], method)
            require(dict(Counter(str(key(f)[0]) for f in files)) == meta["sessions_by_style"], method)
            if method == "dmt_cbt_multimodal":
                full = ROOT / meta["trajectories"]
                require({p.relative_to(full).with_suffix(".json") for p in full.rglob("*.jsonl")} ==
                        {f.relative_to(root) for f in files}, method)
            for f in files:
                require(key(f) in external_keys and read(f), f)
                if method == "dmt_cbt_text":
                    require(read(f) == read(CORPUS / "eval/dialogues" / f.relative_to(root)), f)
                if method == "dmt_cbt_multimodal":
                    check_pair(f, full / f.relative_to(root).with_suffix(".jsonl"))
            print(f"{method}: {len(files)} sessions")
    tools = read(DATA / "Toollib/cbt_tool_library.json")
    require(len(tools) == 40 and all((ROOT / t["image_path"]).is_file() for t in tools), "CBT tools")
    with (DATA / "Homework/activity.csv").open(encoding="utf-8-sig") as stream:
        require(len(list(csv.DictReader(stream))) == 383, "activities")
    require(len(rows(DATA / "DISFA/expression_descriptions.jsonl")) == 1029, "facial cues")
    print("Release checks passed.")


if __name__ == "__main__":
    main()
