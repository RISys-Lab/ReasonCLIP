# Training

How to train ReasonCLIP from the released captions.

## Environment Preparation
> [!NOTE]
> We do not distribute CC12M images. To reproduce training, download the images from [`pixparse/cc12m-wds`](https://huggingface.co/datasets/pixparse/cc12m-wds) separately.

## Stage 1
<details>
<summary>Click to expand data download code</summary>

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="RISys-Lab/ReasonCLIPLite-42M",
    repo_type="dataset",
    local_dir="path/to/s1",
    allow_patterns="*.parquet",
)
```

</details>

```bash
bash scripts/train_s1.sh
```

## Stage 2
<details>
<summary>Click to expand data download code</summary>

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="RISys-Lab/ReasonCLIPPro-16M",
    repo_type="dataset",
    local_dir="path/to/s2",
    allow_patterns="*.parquet",
)
```

</details>

```bash
bash scripts/train_s2.sh
```

## Direct Training (S0-Rea & S0-Des)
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
    repo_id="RISys-Lab/ReasonCLIPLite-42M",
    repo_type="dataset",
    local_dir="path/to/s0-rea/s1",
    allow_patterns="*.parquet",
)
snapshot_download(
    repo_id="RISys-Lab/ReasonCLIPPro-16M",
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
