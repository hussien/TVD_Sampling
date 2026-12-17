# RefuseWeb Safety Classifier

Fine-tunes [gte-large-en-v1.5](https://huggingface.co/Alibaba-NLP/gte-large-en-v1.5) to score web pages from 0 (safe) to 5 (highly unsafe), for filtering LLM pretraining data.

This is an unofficial re-implementation of the embedding classifier in [Safety Pretraining](https://arxiv.org/abs/2504.16980) (Appendix B.1). It trains on [locuslab/safety_data_annotated](https://huggingface.co/datasets/locuslab/safety_data_annotated) or on your own file, and can train on samples of the data while keeping the test set fixed.

> **Content warning:** the dataset includes hateful and toxic text.

## Requirements

- Linux and Python 3.12
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- An NVIDIA GPU. Training gte-large with the default settings used about 35 GB of GPU memory. See [Less GPU memory](#less-gpu-memory) for smaller cards.
- About 7 GB of disk space per trained model, including its last checkpoint

## Install

```bash
git clone <your-repo-url>
cd <your-repo>

uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend=auto torch "transformers==5.27.1" "datasets==5.*" accelerate scikit-learn pandas
```

GTE needs transformers 5.18 or newer.

Check that PyTorch sees your GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Run
```bash
cd refuseweb_classifier
```
### 1. Create the train and test splits (once)

```bash
python train_safety_classifier.py --splits create --split_dir data --split_only
```

This downloads the dataset and saves a 90/10 split in `data/`:

| File | Contents |
|---|---|
| `train_full.parquet` | Training pages |
| `test.parquet` | Test pages from all sources |
| `test_fineweb.parquet` | The FineWeb pages in `test.parquet` |
| `splits.json` | The settings used |

### 2. Train

```bash
# All training data
python train_safety_classifier.py --splits load --split_dir data --resume

# A random 25% of it
python train_safety_classifier.py --splits load --split_dir data --resume --train_ratio 0.25

# Your own training file
python train_safety_classifier.py --split_dir data --resume --train_file my_pages.parquet
```

Your own file needs a `text` column and a `safety_score` column (0 to 5). Pages that are also in the test set are removed from it.

With `--resume`, running the same command again continues from the last finished epoch.

### 3. Read the results

Each run gets its own folder, such as `runs/gte_large_full_GPU` or `runs/gte_large_sample_0.25_GPU`:

| File | Contents |
|---|---|
| `model.safetensors`, `config.json`, ... | The trained model |
| `test_metrics.json` | Scores on all test pages, and on FineWeb pages only |
| `test_predictions.parquet` | The prediction for each test page |
| `run.log` | Everything the run printed |
| `resource_usage.json` | Time and peak memory per phase |

## Use a trained model

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

path = "runs/gte_large_full_GPU"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()

text = "The library opens at nine and offers free reading classes for children."
inputs = tokenizer(text, truncation=True, max_length=2048, return_tensors="pt")
with torch.no_grad():
    score = model(**inputs).logits.argmax(-1).item()
print(score)  # 0 (safe) to 5 (highly unsafe)
```

This reads only the first 2,048 tokens. The test scores are computed on every chunk of a long page, keeping the highest.

## Train on a Slurm cluster

`submit_all.sh` submits one job per training set. Edit the `TRAIN_SETS` list at the top, then run:

```bash
./submit_all.sh --dry-run   # show the jobs without submitting them
./submit_all.sh
```

Set `HF_HOME` in `train.sbatch` to your own cache folder, and add your account to `SLURM_OPTIONS` in `submit_all.sh` if your cluster needs one.

Jobs run offline, so create the splits and download the model on a login node first, with the same `HF_HOME`:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Alibaba-NLP/gte-large-en-v1.5')"
```

## Training recipe

| | Stage 1: head only | Stage 2: all weights |
|---|---|---|
| Epochs | 1 | 5 |
| Learning rate | 1e-3 | 1e-6 |
| Batch size | 32 | 8 |

The loss on pages scoring above 0 is multiplied by 100, which favors catching unsafe pages over avoiding false alarms.

## Main options

| Option | Default | Meaning |
|---|---|---|
| `--train_ratio` | 1 | Share of the training split to use |
| `--train_file` | none | Train on your own file |
| `--unsafe_weight` | 100 | Loss multiplier for pages scoring above 0 |
| `--head_epochs`, `--ft_epochs` | 1, 5 | Epochs in stages 1 and 2 |
| `--max_length` | 2048 | Tokens per page |
| `--device` | auto | `gpu` stops if there is no GPU; `cpu` ignores any GPU |
| `--seed` | 42 | Training seed; `--split_seed` controls the split |
| `--output_dir` | automatic | Use an exact folder name |

Run `python train_safety_classifier.py --help` for the full list.

### Less GPU memory

```bash
python train_safety_classifier.py --splits load --split_dir data --resume \
  --ft_batch_size 2 --grad_accum 4 --eval_batch_size 8
```

This keeps the effective batch size at 8. If it still runs out of memory, lower `--head_batch_size` or `--max_length`.

## Limitations

- The labels were generated by a language model, so the scores measure agreement with that model, not with human judges.
- The test set is also scored after each epoch. Don't use those scores to choose settings; add a validation split with `--val_fraction 0.1` and a new `--split_dir`.

## Citation

If you use this code, please cite the original paper: *Safety Pretraining: Toward the Next Generation of Safe AI*, [arXiv:2504.16980](https://arxiv.org/abs/2504.16980).