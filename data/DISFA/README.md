# DISFA-derived cue descriptions

**English** · [简体中文](README.zh-CN.md)

`expression_descriptions.jsonl` contains 1,029 distinct text cues from the final locally curated library used in our project. Each record has a catalog ID, emotion label, cue description, and structured facial actions. Records are detached from people, images, and video frame indices.

Obtain the original videos and AU annotations through the official DISFA access process. The DISFA use agreement governs use and reuse. For local construction, place the two downloaded folders at `data/DISFA/local/Videos_LeftCamera` and `data/DISFA/local/ActionUnit_Labels`, then run from the repository root:

```bash
python framework/pic_construct.py all
```

The script writes the local image library, metadata, and index under `runs/disfa/`. Use `--subjects` to select the subjects covered by your use. The optional `--with-profiles` step needs DeepFace to generate local demographic estimates for image matching. The text catalog preserves existing curated wording and can be read independently of the local images.
