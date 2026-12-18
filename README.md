<div align="center">

<h1><img src="asset/reasonclip_wordmark_compact.svg" alt="ReasonCLIP" width="70%"></h1>

<h3>ReasonCLIP-58M: Visually Grounded Commonsense Reasoning Supervision for CLIP</h3>

<p>
  <img src="https://img.shields.io/badge/Venue-ECCV%202026-4B5FC1?style=flat-square" alt="Venue: ECCV 2026">
  <a href="https://arxiv.org/abs/2606.26794"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="Paper: arXiv"></a>
  <a href="https://risys-lab.github.io/ReasonCLIP/"><img src="https://img.shields.io/badge/Project-Page-2E8B57?style=flat-square&logo=googlechrome&logoColor=white" alt="Project: Page"></a>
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

- **2026-12-18:** The project page has moved to [risys-lab.github.io/ReasonCLIP](https://risys-lab.github.io/ReasonCLIP/).
- **2026-06-28:** The ReasonCLIP [models](#-models), [datasets and benchmark](#-data) are on Hugging Face, and the paper is on [arXiv](https://arxiv.org/abs/2606.26794).
- **2026-06-18:** ReasonCLIP-58M is accepted to ECCV 2026.

## 🔍 Overview

ReasonCLIP teaches CLIP and SigLIP to reason about images, not only describe them. It continues their pretraining on **58M reasoning captions** grounded in the image. The architecture does not change, so every checkpoint is a drop-in replacement for the original encoder.

<p align="center">
  <img src="doc/method.png" alt="ReasonCLIP training framework" width="100%">
</p>

### Start Here

| I want to… | Go to |
| --- | --- |
| Try a released model | [Quick inference](#quick-inference) |
| Choose a checkpoint | [Models](#-models) · [Full model list](doc/model_card.md) |
| Download the data | [Data](#-data) |
| Evaluate a model | [Evaluation guide](doc/evaluation.md) |
| Train a model | [Training guide](doc/training.md) |

## 🧠 Models

Recommended checkpoint for each backbone:

| Backbone | Checkpoint |
| --- | --- |
| CLIP ViT-B/32 | [ReasonCLIP-B32-S1](https://huggingface.co/RISys-Lab/ReasonCLIP-B32-S1) |
| CLIP ViT-L/14, 224px | [ReasonCLIP-L14-224-S1](https://huggingface.co/RISys-Lab/ReasonCLIP-L14-224-S1) |
| CLIP ViT-L/14, 336px | [ReasonCLIP-L14-336-S1](https://huggingface.co/RISys-Lab/ReasonCLIP-L14-336-S1) |
| SigLIP So400M | [ReasonSigLIP-So14-384-S2](https://huggingface.co/RISys-Lab/ReasonSigLIP-So14-384-S2) |
| SigLIP2 So400M | [ReasonSigLIP2-So14-384-S2](https://huggingface.co/RISys-Lab/ReasonSigLIP2-So14-384-S2) |
| SigLIP2 Giant | [ReasonSigLIP2-go16-384-S2](https://huggingface.co/RISys-Lab/ReasonSigLIP2-go16-384-S2) |

See the [model card](doc/model_card.md) for all 25 checkpoints and their results.

## 📂 Data

| Dataset | Used for |
| --- | --- |
| [ReasonCLIPLite-42M](https://huggingface.co/datasets/RISys-Lab/ReasonCLIPLite-42M) | Stage 1 training |
| [ReasonCLIPPro-16M](https://huggingface.co/datasets/RISys-Lab/ReasonCLIPPro-16M) | Stage 2 training |
| [CC12M-Refined](https://huggingface.co/datasets/RISys-Lab/CC12M-Refined) | Baseline training on descriptive captions |
| [RCLIP-Bench](https://huggingface.co/datasets/RISys-Lab/RCLIP-Bench) | Commonsense reasoning and retrieval evaluation |

The training datasets contain captions only. Download the CC12M images from [pixparse/cc12m-wds](https://huggingface.co/datasets/pixparse/cc12m-wds).

## 🚀 Getting Started

### Quick Inference

ReasonCLIP loads with the standard `transformers` code. Only the model ID changes:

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

## 🔧 Training

See the [training guide](doc/training.md) for Stage 1, Stage 2 and the baselines.

## 🧪 Evaluation

Run the standard benchmarks on one checkpoint:

```bash
bash scripts/eval_single.sh RISys-Lab/ReasonCLIP-B32-S1
```

See the [evaluation guide](doc/evaluation.md) for RCLIP-Bench and the full results table.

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
