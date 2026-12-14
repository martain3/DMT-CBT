# DMTCorpus public subset

**English** · [简体中文](README.zh-CN.md) · [Project](../../README.md)

Both `train/` and `eval/` organize dialogues and trajectories by `<style_id>/<case_id>/session<N>`. The [project page](../../README.md) lists the six interaction styles and their IDs.

- `dialogues/` contains JSON arrays of therapist (`assistant`) and client (`user`) messages, with tool content and descriptions of nonverbal cues where available.
- `trajectories/` contains one JSONL record per turn with the stage, state updates, agent inputs and outputs, tool decisions and homework.
- `eval/continuity/` stores the cross-session state at the end of each session.
- `eval/multimodal/trajectories/` contains multimodal generation records.
- `eval/rollouts/` groups generated conversations by method.

## Usage notes

- Some trajectories have gaps. For turn-level alignment, select entries with `trajectory_status` set to `complete` in the [session manifest](manifest.json).
- `eval/rollouts/model_comparison/dmt_cbt_text/` and `eval/dialogues/` contain the same dialogues. Count them only once when combining files.
- Some names in introductions have been redacted. The release excludes source DISFA images.
