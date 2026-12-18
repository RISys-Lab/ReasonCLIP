# Evaluation

How to evaluate ReasonCLIP and other CLIP-style models.

## Evaluate a Single Model

```bash
bash scripts/eval_single.sh RISys-Lab/ReasonCLIP-B32-S1
```

Replace the argument with any checkpoint from the [model card](model_card.md). Released checkpoints include their processor files, so no processor argument is required. To override the processor manually, pass it as the second argument.
Urban1k retrieval is loaded directly from `fesvhtr/Urban1k` on Hugging Face.

This runs the standard evaluation suite for one checkpoint:

- ImageNet zero-shot classification
- Urban1k retrieval
- MSCOCO retrieval
- Flickr30k retrieval
- WinoGAViL
- compositional evaluation
- SugarCrepe++

## Full ReasonCLIP Evaluation Sweep

```bash
bash scripts/eval_all.sh
```

This script evaluates every released ReasonCLIP checkpoint listed in `model/models_final.sh`. `eval_all.sh` calls `scripts/eval_single.sh` once for each model. If a model list defines an optional `processors` array, those processor paths are used as overrides.

Use this only when reproducing the full table or benchmarking all released models. For normal use, evaluate a single checkpoint with `scripts/eval_single.sh`.

The full sweep covers the same benchmarks as the single-model evaluation above.

## RCLIP Evaluation

```bash
bash scripts/eval_RCLIP.sh
```

RCLIP-Bench is loaded directly from `RISys-Lab/RCLIP-Bench` on Hugging Face by default. The Python entrypoints still accept a local JSONL path via `--data` for compatibility.

This script covers:

- RCLIP commonsense reasoning evaluation
- RCLIP retrieval evaluation

## Individual Evaluation Entrypoints

```bash
python eval/eval_zeroshot_imagenet.py --help
python eval/eval_retrieval.py --help
python eval/eval_winogavil.py --help
python eval/eval_sugarcrepe_pp.py --help
python eval/eval_RCLIP.py --help
```
