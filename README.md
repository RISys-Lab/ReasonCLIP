<div align="center">

<h1><img src="asset/reasonclip_wordmark_compact.svg" alt="ReasonCLIP" width="70%"></h1>

<h3>ReasonCLIP-58M: Visually Grounded Commonsense Reasoning Supervision for CLIP</h3>

<p>
  <img src="https://img.shields.io/badge/Venue-ECCV%202026-4B5FC1?style=flat-square" alt="Venue: ECCV 2026">
  <a href="https://arxiv.org/abs/2606.26794"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="Paper: arXiv"></a>
  <a href="https://risys-lab.github.io/ReasonCLIP/"><img src="https://img.shields.io/badge/Project-Page-2E8B57?style=flat-square&logo=googlechrome&logoColor=white" alt="Project: Page"></a>
  <a href="https://www.sczhang.com/reasonclip/playground/"><img src="https://img.shields.io/badge/Demo-Playground-8A4FBF?style=flat-square" alt="Demo: Playground"></a>
  <a href="https://huggingface.co/collections/RISys-Lab/reasonclip-models"><img src="https://img.shields.io/badge/Models-Hugging%20Face-E08A00?style=flat-square&logo=huggingface&logoColor=white" alt="Models: Hugging Face"></a>
  <a href="https://huggingface.co/collections/RISys-Lab/reasonclip-data"><img src="https://img.shields.io/badge/Datasets-Hugging%20Face-E08A00?style=flat-square&logo=huggingface&logoColor=white" alt="Datasets: Hugging Face"></a>
  <a href="https://huggingface.co/datasets/RISys-Lab/RCLIP-Bench"><img src="https://img.shields.io/badge/Benchmark-Hugging%20Face-E08A00?style=flat-square&logo=huggingface&logoColor=white" alt="Benchmark: Hugging Face"></a>
  <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/"><img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-6E7781?style=flat-square" alt="License: CC BY-NC-SA 4.0"></a>
</p>

<p><img src="asset/divider.svg" alt="" width="100%" height="3"></p>

<p>Sicheng Zhang<sup>1</sup>, Muzammal Naseer<sup>1,2,*</sup>, Binzhu Xie<sup>3</sup>, Naufal Suryanto<sup>1</sup>, Shi Qiu<sup>3</sup>, Jamal Bentahar<sup>1</sup>, Naveed Akhtar<sup>4</sup>, Mubarak Shah<sup>5</sup></p>

<p><sub><sup>1</sup> Khalifa University &nbsp; <sup>2</sup> University of Western Australia &nbsp; <sup>3</sup> The Chinese University of Hong Kong<br><sup>4</sup> University of Melbourne &nbsp; <sup>5</sup> University of Central Florida &nbsp; <sup>*</sup> Corresponding author</sub></p>

<p>
  <a href="#-news">News</a> &nbsp;•&nbsp;
  <a href="#-overview">Overview</a> &nbsp;•&nbsp;
  <a href="#-models">Models</a> &nbsp;•&nbsp;
  <a href="#-data">Data</a> &nbsp;•&nbsp;
  <a href="#-getting-started">Getting&nbsp;Started</a> &nbsp;•&nbsp;
  <a href="#-training">Training</a> &nbsp;•&nbsp;
  <a href="#-evaluation">Evaluation</a> &nbsp;•&nbsp;
  <a href="#-citation">Citation</a> &nbsp;•&nbsp;
  <a href="#-license">License</a>
</p>

<p><img src="asset/divider.svg" alt="" width="100%" height="3"></p>

</div>

## 📰 News

- **2026-06-28:** Release ReasonCLIP Datasets, Benchmark and Models.
- **2026-06-18:** ReasonCLIP-58M was accepted to ECCV 2026.

## 🔍 Overview

ReasonCLIP is a CLIP-style training framework for improving visual representation learning with reasoning-aware supervision. This repository currently contains staged training recipes, evaluation pipelines, and integration examples for downstream multimodal experiments.

<p align="center">
  <img src="doc/method.png" alt="ReasonCLIP training framework" width="100%">
</p>

## 🧠 Models

All released checkpoints are in the [ReasonCLIP model collection](https://huggingface.co/collections/RISys-Lab/reasonclip-models). See the [model card](doc/model_card.md) for details.

## 📂 Data

| Dataset | Used for | Link |
| :--- | :--- | :--- |
| **CLIPReasonLite-42M** | Stage 1 training | [🤗 Link](https://huggingface.co/datasets/RISys-Lab/CLIPReasonLite-42M) |
| **CLIPReasonPro-16M** | Stage 2 training | [🤗 Link](https://huggingface.co/datasets/RISys-Lab/CLIPReasonPro-16M) |
| **CC12M-Refined** | Direct training with descriptive supervision | [🤗 Link](https://huggingface.co/datasets/RISys-Lab/CC12M-Refined) |
| **RCLIP-Bench** | Commonsense reasoning and retrieval evaluation | [🤗 Link](https://huggingface.co/datasets/RISys-Lab/RCLIP-Bench) |

See the [dataset card](doc/dataset_card.md) for details.

## 🚀 Getting Started

### Quick Inference

ReasonCLIP **does not modify any model architecture**. For inference/loading, please use the **official Hugging Face `transformers` code path**. You only need to replace the model ID with a ReasonCLIP checkpoint.

- Inference with ReasonCLIP or ReasonSigLIP
```python
from PIL import Image
import requests
from transformers import AutoModel, AutoProcessor

model_id = "RISys-Lab/ReasonCLIP-B32-S1"
model = AutoModel.from_pretrained(model_id)
processor = AutoProcessor.from_pretrained(model_id)

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

inputs = processor(text=["a photo of a cat", "a photo of a dog"], images=image, return_tensors="pt", padding=True)

outputs = model(**inputs)
logits_per_image = outputs.logits_per_image
probs = logits_per_image.softmax(dim=1)
```

### Quick Evaluation

Evaluate one checkpoint with the standard benchmark suite:

```bash
bash scripts/eval_single.sh RISys-Lab/ReasonCLIP-B32-S1
```

To reproduce the full released-model table, run the full sweep:

```bash
bash scripts/eval_all.sh
```

## 🔧 Training

### Environment Preparation
> [!NOTE]
> We do not distribute CC12M images. To reproduce training, download the images from [`pixparse/cc12m-wds`](https://huggingface.co/datasets/pixparse/cc12m-wds) separately.

### Stage 1
<details>
<summary>Click to expand data download code</summary>

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="RISys-Lab/CLIPReasonLite-42M",
    repo_type="dataset",
    local_dir="path/to/s1",
    allow_patterns="*.parquet",
)
```

</details>

```bash
bash scripts/train_s1.sh
```

### Stage 2
<details>
<summary>Click to expand data download code</summary>

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="RISys-Lab/CLIPReasonPro-16M",
    repo_type="dataset",
    local_dir="path/to/s2",
    allow_patterns="*.parquet",
)
```

</details>

```bash
bash scripts/train_s2.sh
```

### Direct Training (S0-Rea & S0-Des)
<details>
<summary>Click to expand data download code</summary>

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="RISys-Lab/CC12M-Refined",
    repo_type="dataset",
    local_dir="path/to/s0-des",
    allow_patterns="*.parquet",
)
```

</details>
Descriptive supervision:

```bash
bash scripts/train_des_direct.sh
```
<details>
<summary>Click to expand data download code</summary>

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="RISys-Lab/CLIPReasonLite-42M",
    repo_type="dataset",
    local_dir="path/to/s0-rea/s1",
    allow_patterns="*.parquet",
)
snapshot_download(
    repo_id="RISys-Lab/CLIPReasonPro-16M",
    repo_type="dataset",
    local_dir="path/to/s0-rea/s2",
    allow_patterns="*.parquet",
)
```

</details>
Reasoning supervision:

```bash
bash scripts/train_rea_direct.sh
```

## 🧪 Evaluation

### Evaluate a Single Model

```bash
bash scripts/eval_single.sh RISys-Lab/ReasonCLIP-B32-S1
```

Replace the argument with any checkpoint from the [model card](doc/model_card.md). Released checkpoints include their processor files, so no processor argument is required. To override the processor manually, pass it as the second argument.
Urban1k retrieval is loaded directly from `fesvhtr/Urban1k` on Hugging Face.

This runs the standard evaluation suite for one checkpoint:

- ImageNet zero-shot classification
- Urban1k retrieval
- MSCOCO retrieval
- Flickr30k retrieval
- WinoGAViL
- compositional evaluation
- SugarCrepe++

### Full ReasonCLIP Evaluation Sweep

```bash
bash scripts/eval_all.sh
```

This script evaluates every released ReasonCLIP checkpoint listed in `model/models_final.sh`. `eval_all.sh` calls `scripts/eval_single.sh` once for each model. If a model list defines an optional `processors` array, those processor paths are used as overrides.

Use this only when reproducing the full table or benchmarking all released models. For normal use, evaluate a single checkpoint with `scripts/eval_single.sh`.

The full sweep covers the same benchmarks as the single-model evaluation above.

### RCLIP Evaluation

```bash
bash scripts/eval_RCLIP.sh
```

RCLIP-Bench is loaded directly from `RISys-Lab/RCLIP-Bench` on Hugging Face by default. The Python entrypoints still accept a local JSONL path via `--data` for compatibility.

This script covers:

- RCLIP commonsense reasoning evaluation
- RCLIP retrieval evaluation

### Individual Evaluation Entrypoints

```bash
python eval/eval_zeroshot_imagenet.py --help
python eval/eval_retrieval.py --help
python eval/eval_winogavil.py --help
python eval/eval_sugarcrepe_pp.py --help
python eval/eval_RCLIP.py --help
```

---

<!-- ## Integration

The repository also includes a `llava_next/` directory for downstream multimodal work. -->

<!-- All evaluations were conducted using [lmms_eval](https://github.com/EvolvingLMMs-Lab/lmms-eval). -->

## 📝 Citation

If you find ReasonCLIP useful in your research, please consider citing our paper:

```bibtex
@inproceedings{zhang2026reasonclip,
  title={ReasonCLIP-58M: Visually Grounded Commonsense Reasoning Supervision for CLIP},
  author={Zhang, Sicheng and Naseer, Muzammal and Xie, Binzhu and Suryanto, Naufal and Qiu, Shi and Bentahar, Jamal and Akhtar, Naveed and Shah, Mubarak},
  booktitle={European Conference on Computer Vision},
  pages={205--226},
  year={2026},
  organization={Springer}
}
```

## 📜 License

This work is licensed under a [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/).

---

<p align="center">
  <a href="https://github.com/RISys-Lab"><img src="https://github.com/RISys-Lab.png?size=200" alt="RISys-Lab" width="40"></a><br>
  <sub>Developed at <a href="https://github.com/RISys-Lab"><b>Robust Intelligent Systems Lab (RISys-Lab)</b></a>, Khalifa University</sub>
</p>
