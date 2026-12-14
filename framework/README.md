# Framework

**English** · [简体中文](README.zh-CN.md) · [Model downloads and paths](../README.md#lora-adapters)

Commands use paths relative to the repository root. API settings come from `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `OPENAI_MODEL`, or from a private YAML configuration such as `framework/config.local.yaml`. Keep model weights under `models/` or supply their paths in the private configuration.

- `interaction.py` runs the text-based DMTCorpus construction pipeline, including the textual multimodal cues, state updates, tool selection and homework.
- `multimodal/interaction.py` runs the image-grounded variant. Prepare the local DISFA library as described in [the data instructions](../data/DISFA/README.md). Specify your local backbone and adapter directories in `multimodal/config.yaml` or a private copy. The client simulator still uses the configured API.
- `batch_generate.py` runs multiple client ranges with the same generation pipeline. With one key it can use the shell configuration. Provide a local keys file for multiple workers.
- `build_datasets_compair_from_train_base.py` exports the dialogue view from generated trajectories. `filter.py` applies the session filtering rules. Provide the generated CTRS ratings when applying the score filter.
- `rewrite_dataset_surface.py` runs the optional dialogue surface rewrite according to `rewrite.yaml`.

```bash
python framework/interaction.py --config framework/config.yaml
python framework/build_datasets_compair_from_train_base.py
```

The generation, conversion and filtering outputs are written under `runs/`. The release data under `data/DMTCorpus/` remains available for evaluation.

## Case and style selection

`start_client_index` and `end_client_index` select a range of profiles using zero-based indices with an exclusive end. Output paths preserve the original case IDs.

Use `hyperparameters.style` to select one style for text generation or `hyperparameters.style_ids` to select multiple styles for multimodal generation. See the [project page](../README.md) for style IDs and `prompts/` for the templates.

To filter generated sessions, set `dataset_root` to `runs/dialogues`, both indices to `null`, and `output_dir` to `runs/generated_ctrs` in `evaluation/ctrs/ctrs_eval_config.yaml`. Run the six CTRS evaluators and then `python framework/filter.py --ctrs-root runs/generated_ctrs`. The released sessions remain unchanged.

Place local embedding weights in `models/embedding/`. After preparing DISFA and local models, run `python framework/multimodal/interaction.py --config framework/multimodal/config.yaml`. Use `--config` to select a private `*.local.yaml` file.
