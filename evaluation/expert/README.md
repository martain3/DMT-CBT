# Expert pairwise evaluation

**English** · [简体中文](README.zh-CN.md)

Two licensed professionals independently assess anonymous dialogue pairs presented in randomized order. They use the four dimensions and the original 0–3 anchors in the [rubric](rubric.zh-CN.md), reproduced from [the pairwise evaluator](../pairwise/compair.py). For each dimension, each expert chooses one dialogue.

- **Helpfulness (帮助性)**
- **Empathy (共情)**
- **Logical coherence (逻辑连贯性)**
- **Guidance (指导性)**

Preference rates are computed from the individual choices, and inter-rater agreement is reported using Cohen's kappa.
