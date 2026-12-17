#!/usr/bin/env python3
"""Two-stage training of a 0-5 web-text safety classifier.

Unofficial re-implementation of the embedding classifier in "Safety Pretraining"
(arXiv 2504.16980, Appendix B.1). The authors have not released training code.

From the paper (gte-large): six-class head; stage 1 = head only, 1 epoch, lr 1e-3,
batch 32; stage 2 = all weights, 5 epochs, lr 1e-6, batch 8, weight decay 0.001;
loss on examples with score > 0 multiplied by lambda = 100; sequence length 2048
(Table 3). Final evaluation scores every chunk of a long page and takes the maximum.

NOT in the paper, so chosen here: the splits, seed, warmup, LR schedule, loss
normalisation, gradient clipping, stage-1 weight decay, deduplication, and cutting
long pages to their first --max_length tokens during training.

Train and test splits are saved once in --split_dir and reused by every run. The test set
is scored after each epoch and at the end; it never affects training or which model is kept.
Each model is saved in its own folder, named after the base model and training data:

    python train_safety_classifier.py --splits create --split_dir data --split_only
    python train_safety_classifier.py --splits load --split_dir data
        -> runs/gte_large_full_GPU
    python train_safety_classifier.py --splits load --split_dir data --train_ratio 0.1
        -> runs/gte_large_sample_0.1_GPU
    python train_safety_classifier.py --split_dir data --train_file my_pages.parquet
        -> runs/gte_large_my_pages_GPU, tested on data/test.parquet
        
    python train_safety_classifier.py --split_dir splits --resume --train_file n_TVD_0.1.parquet

The folder ends in _GPU or _CPU, whichever the run used.

Each folder also holds run.log, with everything the run printed, errors included, and
resource_usage.json, with the time and peak memory of each phase.
"""
import argparse
import contextlib
import glob
import hashlib
import inspect
import itertools
import json
import logging
import os
import platform
import re
import shlex
import signal
import sys
import threading
import time

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn.functional as F
import transformers
from datasets import ClassLabel, Dataset, load_dataset
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

NUM_LABELS = 6


def run_name(args):
    """<model>_<training data>_<device>, e.g. gte_large_sample_0.1_GPU."""
    base = os.path.basename(args.base_model.rstrip("/")).lower()
    match = re.match(r"gte-(small|base|large)", base)
    parts = [match.group(0) if match else base]
    if args.train_file:
        parts.append(os.path.splitext(os.path.basename(args.train_file))[0])
    if args.max_train_samples:
        parts.append(f"sample_{args.max_train_samples}")
    elif args.train_ratio < 1:
        parts.append(f"sample_{args.train_ratio:g}")
    elif not args.train_file:
        parts.append("full")
    name = re.sub(r"[^A-Za-z0-9.]+", "_", "_".join(parts)).strip("_")
    return f"{name}_{args.device.upper()}"


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--base_model", default="Alibaba-NLP/gte-large-en-v1.5")
    p.add_argument("--dataset", default="locuslab/safety_data_annotated",
                   help="Hub dataset id, or a local .parquet/.jsonl/.json/.csv file")
    p.add_argument("--text_column", default="text")
    p.add_argument("--label_column", default="safety_score")
    p.add_argument("--runs_dir", default="runs",
                   help="models go to <runs_dir>/<model>_<training data>_<CPU or GPU>")
    p.add_argument("--output_dir", default=None,
                   help="use exactly this folder instead of the automatic name")
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto",
                   help="auto: GPU if there is one; gpu: stop if there is none; cpu: "
                        "ignore any GPU")
    p.add_argument("--max_length", type=int, default=2048)
    # Splits
    p.add_argument("--splits", choices=["auto", "load", "create"], default="load",
                   help="load: use the files in --split_dir; create: make new ones there "
                        "(never overwrites); auto: load if present, otherwise create")
    p.add_argument("--split_dir", default="splits")
    p.add_argument("--train_file", default=None,
                   help="train on this file (.parquet, .jsonl, .json or .csv) instead of "
                        "the training split; rows that are in the test set are removed")
    p.add_argument("--test_file", default=None,
                   help="with --train_file: test on this file instead of "
                        "<split_dir>/test.parquet")
    p.add_argument("--split_only", action="store_true",
                   help="prepare the split files, then stop without training")
    p.add_argument("--test_fraction", type=float, default=0.1)
    p.add_argument("--val_fraction", type=float, default=0.0,
                   help="optional third split for choosing settings; 0 means none")
    p.add_argument("--split_seed", type=int, default=42,
                   help="controls the split only; --seed controls training")
    size = p.add_mutually_exclusive_group()
    size.add_argument("--train_ratio", type=float, default=1.0,
                      help="share of the training split to use, e.g. 0.1; 1 means all. "
                           "Smaller samples sit inside larger ones")
    size.add_argument("--max_train_samples", type=int, default=None,
                      help="like --train_ratio, but as a number of rows")
    p.add_argument("--seed", type=int, default=42)
    # Loss
    p.add_argument("--unsafe_weight", type=float, default=100.0,
                   help="lambda: loss multiplier for examples with score > 0")
    p.add_argument("--loss_reduction", choices=["weighted_mean", "mean"],
                   default="weighted_mean",
                   help="weighted_mean divides by the summed weights (as PyTorch's "
                        "CrossEntropyLoss(weight=...) does); mean divides by batch size")
    p.add_argument("--binary_threshold", type=int, default=1, choices=range(1, 6),
                   help="score >= this counts as unsafe in the saved predictions")
    # Stage 1: head only
    p.add_argument("--head_epochs", type=float, default=1)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--head_batch_size", type=int, default=32)
    # Stage 2: all weights
    p.add_argument("--ft_epochs", type=float, default=5)
    p.add_argument("--ft_lr", type=float, default=1e-6)
    p.add_argument("--ft_batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=1,
                   help="stage 2: lower --ft_batch_size and raise this if out of memory")
    p.add_argument("--weight_decay", type=float, default=0.001)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--resume", action="store_true",
                   help="continue from the last stage-2 checkpoint in --output_dir")
    p.add_argument("--report_to", default="none", help="e.g. wandb, tensorboard")
    args = p.parse_args()
    if not (args.test_fraction > 0 and args.val_fraction >= 0
            and args.test_fraction + args.val_fraction < 1):
        p.error("--test_fraction must be above 0, --val_fraction at least 0, and their "
                "sum below 1")
    if not 0 < args.train_ratio <= 1:
        p.error("--train_ratio must be above 0 and at most 1")
    if args.max_train_samples is not None and args.max_train_samples < 1:
        p.error("--max_train_samples must be at least 1")
    if args.train_file:
        if args.split_only or args.splits == "create":
            p.error("--train_file cannot be combined with --split_only or --splits create")
        args.test_file = args.test_file or os.path.join(args.split_dir, "test.parquet")
        for path in (args.train_file, args.test_file):
            if not os.path.isfile(path):
                p.error(f"file not found: {path}")
    elif args.test_file:
        p.error("--test_file needs --train_file")

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # nothing has touched the GPU yet
    has_gpu = torch.cuda.is_available()
    if args.device == "gpu" and not has_gpu:
        p.error("--device gpu was requested, but PyTorch finds no GPU")
    args.device = "gpu" if has_gpu else "cpu"
    if not args.output_dir:
        args.output_dir = os.path.join(args.runs_dir, run_name(args))
    return args


# ---------------------------------------------------------------- run log

def describe_device():
    """E.g. 'GPU (NVIDIA H100, 79.6 GB)' or 'CPU (AMD EPYC 9655, 24 cores)'."""
    if torch.cuda.is_available():
        memory = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        return f"GPU ({torch.cuda.get_device_name(0)}, {memory:.1f} GB)"
    model = platform.processor() or platform.machine()
    with contextlib.suppress(OSError, AttributeError):
        with open("/proc/cpuinfo") as f:
            model = re.search(r"model name\s*:\s*(.+)", f.read()).group(1)
    cores = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
             else os.cpu_count())
    return f"CPU ({model}, {cores} cores)"


class RunLog:
    """Copy everything printed to <run folder>/run.log as well as the screen.

    Output is held in memory until open() is called, so a run that is refused because the
    folder belongs to another experiment leaves that folder's log untouched.
    """

    class Stream:
        def __init__(self, screen, log):
            self.screen, self.log, self.partial = screen, log, ""

        def write(self, text):
            self.screen.write(text)
            *lines, self.partial = (self.partial + text).split("\n")
            for line in lines:
                self.log.add(line)
            # A progress bar redraws one line with \r; only its latest state matters.
            self.partial = self.partial[self.partial.rfind("\r") + 1:]
            return len(text)

        def flush(self):
            self.screen.flush()

        def __getattr__(self, name):
            return getattr(self.screen, name)

    def __init__(self):
        self.file, self.held = None, []
        old = sys.stderr
        sys.stdout = self.Stream(sys.stdout, self)
        sys.stderr = self.Stream(sys.stderr, self)
        # Library loggers kept a reference to the original stderr when imported.
        for name in (None, "transformers", "datasets", "accelerate", "huggingface_hub"):
            for handler in logging.getLogger(name).handlers:
                if getattr(handler, "stream", None) is old:
                    handler.setStream(sys.stderr)

    def add(self, line):
        line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line.rstrip("\r"))
        line = line[line.rfind("\r") + 1:].rstrip()
        if not line:
            return
        if self.file is None:
            self.held.append(line)
        else:
            self.file.write(line + "\n")

    def open(self, folder):
        # Line buffering keeps the log current even if the job is killed.
        self.file = open(os.path.join(folder, "run.log"), "a", buffering=1,
                         encoding="utf-8")
        job = os.environ.get("SLURM_JOB_ID", "none")
        self.file.write(
            f"\n{'=' * 78}\nStarted {time.strftime('%Y-%m-%d %H:%M:%S %Z')} on "
            f"{platform.node()} | Slurm job: {job}\n"
            f"Device: {describe_device()}\n"
            f"python {platform.python_version()}, torch {torch.__version__}, "
            f"transformers {transformers.__version__}\n"
            f"Command: {shlex.join(sys.argv)}\n{'=' * 78}\n")
        for line in self.held:
            self.file.write(line + "\n")
        self.held = []


# ---------------------------------------------------------------- time and memory

class Usage:
    """Time and peak memory per phase.

    Exactly one phase is active at any moment: entering a nested phase, such as validation
    during training, pauses the outer one. Phase times therefore add up to the total.
    """

    GB = 1024 ** 3

    def __init__(self):
        self.process = psutil.Process()
        self.cuda = torch.cuda.is_available()
        if self.cuda:
            torch.cuda.init()
        self.phases = {}
        created = self.process.create_time()
        self.started = time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(created))
        self.lock = threading.Lock()
        self.cpu_peak = 0
        self.current = "startup"
        self.since = time.perf_counter() - max(0.0, time.time() - created)
        self._sample()
        threading.Thread(target=self._watch, daemon=True).start()

    def _sample(self):
        """This process plus memory that belongs only to its data-loading workers."""
        used = self.process.memory_info().rss
        with contextlib.suppress(psutil.Error):
            for child in self.process.children(recursive=True):
                with contextlib.suppress(psutil.Error):
                    used += child.memory_full_info().uss
        with self.lock:
            self.cpu_peak = max(self.cpu_peak, used)

    def _watch(self):
        while True:
            time.sleep(1)
            with contextlib.suppress(Exception):
                self._sample()

    def _switch(self, name):
        """Credit the time and peaks so far to the current phase, then start another."""
        if self.cuda:
            with contextlib.suppress(Exception):  # the GPU may be in a failed state
                torch.cuda.synchronize()
        self._sample()
        now = time.perf_counter()
        p = self.phases.setdefault(self.current, {
            "seconds": 0.0, "cpu_peak_gb": 0.0, "gpu_peak_gb": 0.0, "gpu_reserved_gb": 0.0})
        p["seconds"] += now - self.since
        with self.lock:
            p["cpu_peak_gb"] = max(p["cpu_peak_gb"], self.cpu_peak / self.GB)
            self.cpu_peak = 0
        if self.cuda:
            p["gpu_peak_gb"] = max(p["gpu_peak_gb"],
                                   torch.cuda.max_memory_allocated() / self.GB)
            p["gpu_reserved_gb"] = max(p["gpu_reserved_gb"],
                                       torch.cuda.max_memory_reserved() / self.GB)
            torch.cuda.reset_peak_memory_stats()
        self.current, self.since = name, now
        self._sample()

    @contextlib.contextmanager
    def phase(self, name):
        outer = "other" if self.current == "startup" else self.current
        self._switch(name)
        try:
            yield
        finally:
            self._switch(outer)

    def report(self, folder, status):
        self._switch("other")
        total = sum(p["seconds"] for p in self.phases.values())
        peak = {k: max(p[k] for p in self.phases.values())
                for k in ("cpu_peak_gb", "gpu_peak_gb", "gpu_reserved_gb")}

        def row(name, p):
            hours, rest = divmod(round(p["seconds"]), 3600)
            clock = f"{hours}:{rest // 60:02d}:{rest % 60:02d}"
            gpu = (f"{p['gpu_peak_gb']:>10.2f}{p['gpu_reserved_gb']:>14.2f}" if self.cuda
                   else f"{'-':>10}{'-':>14}")
            share = 100 * p["seconds"] / total
            return f"{name:<22}{clock:>10}{share:>8.1f}%{p['cpu_peak_gb']:>10.2f}{gpu}"

        print(f"\n=== Time and peak memory by phase ({status}) ===")
        print("Device:", describe_device())
        header = (f"{'Phase':<22}{'h:mm:ss':>10}{'Share':>9}{'CPU GB':>10}{'GPU GB':>10}"
                  f"{'GPU reserved':>14}")
        print(header, "-" * len(header), sep="\n")
        for name, p in self.phases.items():
            print(row(name, p))
        print("-" * len(header), row("Total / highest", {"seconds": total, **peak}), sep="\n")

        session = {
            "started": self.started, "status": status, "device": describe_device(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "gpu": torch.cuda.get_device_name(0) if self.cuda else None,
            "gpu_total_gb": (round(torch.cuda.get_device_properties(0).total_memory
                                   / self.GB, 2) if self.cuda else None),
            "total_seconds": round(total, 1),
            **{k: round(v, 3) for k, v in peak.items()},
            "phases": {n: {k: round(v, 3) for k, v in p.items()}
                       for n, p in self.phases.items()},
        }
        path = os.path.join(folder, "resource_usage.json")
        sessions = []
        with contextlib.suppress(OSError, ValueError):
            with open(path) as f:
                sessions = json.load(f)
        with open(path + ".tmp", "w") as f:  # one entry per start or resume
            json.dump(sessions + [session], f, indent=2)
        os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- data

def read_raw(source):
    ext = os.path.splitext(source)[1].lower()
    if os.path.isfile(source):
        kind = {".parquet": "parquet", ".csv": "csv", ".json": "json", ".jsonl": "json"}
        if ext not in kind:
            raise SystemExit(f"Unsupported file type: {ext}")
        return load_dataset(kind[ext], data_files=source, split="train")
    if ext in (".parquet", ".csv", ".json", ".jsonl"):
        raise SystemExit(f"File not found: {source}")
    return load_dataset(source, split="train")


def read_clean(source, args):
    """Load one source as a DataFrame with text, labels and, if known, is_fineweb."""
    ds = read_raw(source)
    for col in (args.text_column, args.label_column):
        if col not in ds.column_names:
            raise SystemExit(f"Column {col!r} not found. Available: {ds.column_names}")

    keep = [args.text_column, args.label_column]
    if "dump" in ds.column_names:
        keep.append("dump")
    df = ds.select_columns(keep).to_pandas()
    df = df.rename(columns={args.text_column: "text", args.label_column: "labels"})

    n0 = len(df)
    df = df.dropna(subset=["text", "labels"])
    df = df[df["text"].str.strip() != ""]
    labels = df["labels"].astype(float)
    if not (labels.between(0, 5) & (labels % 1 == 0)).all():
        raise SystemExit("Labels must be whole numbers from 0 to 5.")
    df["labels"] = labels.astype(int)
    n1 = len(df)
    # Identical texts in both splits would inflate validation scores. Where copies
    # disagree on the score, keep the most severe one.
    df = df.sort_values("labels", ascending=False, kind="stable").drop_duplicates("text")
    df = df.sort_index()
    print(f"{source}: {n0} rows loaded, {n0 - n1} empty removed, "
          f"{n1 - len(df)} duplicates removed")

    # FineWeb rows carry a Common Crawl dump id; other rows come from toxicity corpora.
    if "dump" in df:
        df["is_fineweb"] = df.pop("dump").astype(str).str.startswith("CC-MAIN")
    return df


def to_dataset(df):
    ds = Dataset.from_pandas(df, preserve_index=False)
    return ds.cast_column("labels", ClassLabel(names=[str(i) for i in range(NUM_LABELS)]))


def fineweb_rows(df):
    if "dump" not in df:
        return pd.Series(False, index=df.index)
    return df["dump"].astype(str).str.startswith("CC-MAIN")


def balanced_order(df, label, fineweb, seed):
    """Shuffle so that any slice of the result keeps the mix of scores and sources."""
    df = df.assign(_fineweb=fineweb).sample(frac=1, random_state=seed)
    df = df.reset_index(drop=True)
    groups = df.groupby([label, "_fineweb"])[label]
    position = (groups.cumcount() + 0.5) / groups.transform("size")
    order = np.argsort(position.to_numpy(), kind="stable")
    return df.drop(columns="_fineweb").iloc[order].reset_index(drop=True)


def create_splits(args, paths):
    """Split the dataset and save it, keeping every original column."""
    df = read_raw(args.dataset).to_pandas()
    text, label = args.text_column, args.label_column
    for col in (text, label):
        if col not in df:
            raise SystemExit(f"Column {col!r} not found. Available: {list(df.columns)}")
    df = df.dropna(subset=[text, label])
    df = df[df[text].str.strip() != ""]
    df = df.sort_values(label, ascending=False, kind="stable")
    df = df.drop_duplicates(text).sort_index().reset_index(drop=True)

    # In this order, first comes the test set, then validation if asked for, then
    # training, whose first N rows are a balanced random sample.
    df = balanced_order(df, label, fineweb_rows(df), args.split_seed)

    n_test = round(len(df) * args.test_fraction)
    n_val = round(len(df) * args.val_fraction)
    parts = {"train": df.iloc[n_test + n_val:], "test": df.iloc[:n_test]}
    if args.val_fraction > 0:
        parts["val"] = df.iloc[n_test:n_test + n_val]
    if not all(len(part) for part in parts.values()):
        raise SystemExit("These fractions leave an empty split.")
    test = parts["test"]
    if fineweb_rows(test).any():
        parts["test_fineweb"] = test[fineweb_rows(test)]

    os.makedirs(args.split_dir, exist_ok=True)
    for name, part in parts.items():  # write fully, then rename into place
        part.to_parquet(paths[name] + ".tmp", index=False)
    for name in parts:
        os.replace(paths[name] + ".tmp", paths[name])
    with open(paths["info"], "w") as f:
        json.dump({**split_settings(args), "rows": {k: len(v) for k, v in parts.items()}},
                  f, indent=2)
    print(f"Created splits in {args.split_dir}:", {k: len(v) for k, v in parts.items()})


def split_settings(args):
    return {"dataset": args.dataset, "test_fraction": args.test_fraction,
            "val_fraction": args.val_fraction, "split_seed": args.split_seed}


def prepare_split_files(args):
    """Create or find the split files, following --splits. Returns their paths."""
    paths = {"train": "train_full.parquet", "val": "val.parquet", "test": "test.parquet",
             "test_fineweb": "test_fineweb.parquet", "info": "splits.json"}
    paths = {k: os.path.join(args.split_dir, v) for k, v in paths.items()}
    saved = {}
    if os.path.exists(paths["info"]):
        with open(paths["info"]) as f:
            saved = json.load(f)
    expected = ["train", "test"] + (["val"] if "val" in saved.get("rows", {}) else [])
    found = {k: os.path.exists(paths[k]) for k in expected}
    if any(found.values()) and not all(found.values()):
        missing = [os.path.basename(paths[k]) for k, ok in found.items() if not ok]
        raise SystemExit(f"{args.split_dir} is missing {missing}. Restore it, or use a "
                         "new --split_dir.")
    exists = all(found.values())
    if args.splits == "load" and not exists:
        raise SystemExit(f"No split files in {args.split_dir}. Use --splits create first.")
    if args.splits == "create" and exists:
        raise SystemExit(f"{args.split_dir} already has split files. Use --splits load, or "
                         "give a new --split_dir.")
    if not exists:
        if int(os.environ.get("WORLD_SIZE", 1)) > 1:
            raise SystemExit("Create the splits first, in one process, with --split_only.")
        create_splits(args, paths)
        return paths

    if args.splits == "auto" and saved:
        saved.setdefault("val_fraction", 0.0)  # files from before this option existed
        changed = {k: (saved.get(k), v) for k, v in split_settings(args).items()
                   if saved.get(k) != v}
        if changed:
            raise SystemExit(f"{args.split_dir} was made with other settings (saved, "
                             f"requested): {changed}. Use --splits load to accept the "
                             "saved files, or a new --split_dir.")
    print(f"Loading existing splits from {args.split_dir}")
    return paths


def fingerprint(ds):
    return hashlib.sha256("\0".join(sorted(ds["text"])).encode()).hexdigest()[:12]


def load_splits(args):
    if args.train_file:
        names = ["train", "test"]
        frames = {"train": read_clean(args.train_file, args),
                  "test": read_clean(args.test_file, args)}
        in_test = frames["train"]["text"].isin(set(frames["test"]["text"]))
        print(f"Training file: {args.train_file}\nTest file: {args.test_file}\n"
              f"Removed {int(in_test.sum())} training rows that are also in the test set")
        frames["train"] = frames["train"][~in_test]
        if frames["train"].empty:
            raise SystemExit("No training rows are left.")
        # The saved training split is already in balanced order; keep its samples as is.
        own = os.path.join(args.split_dir, "train_full.parquet")
        if not (os.path.exists(own) and os.path.samefile(own, args.train_file)):
            df = frames["train"]
            fineweb = df["is_fineweb"] if "is_fineweb" in df else False
            frames["train"] = balanced_order(df, "labels", fineweb, args.split_seed)
    else:
        paths = prepare_split_files(args)
        names = [k for k in ("train", "val", "test") if os.path.exists(paths[k])]
        frames = {k: read_clean(paths[k], args) for k in names}
    for a, b in itertools.combinations(names, 2):
        shared = int(frames[a]["text"].isin(set(frames[b]["text"])).sum())
        if shared:
            raise SystemExit(f"{shared} rows are in both the {a} and {b} files.")
    # Only the training split is ever sampled; the test set is always used whole.
    total = len(frames["train"])
    n = args.max_train_samples or max(1, round(total * args.train_ratio))
    frames["train"] = frames["train"].head(n)
    print(f"Training on {len(frames['train'])} of {total} training rows")

    splits = {k: to_dataset(v) for k, v in frames.items()}
    for name, part in splits.items():
        counts = np.bincount(part["labels"], minlength=NUM_LABELS).tolist()
        print(f"{name:5s} {len(part):6d} rows | per score 0-5: {counts} | "
              f"fingerprint {fingerprint(part)}")
    return splits


# ---------------------------------------------------------------- model

def load_model(args, tokenizer):
    model, info = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=NUM_LABELS,
        problem_type="single_label_classification",
        id2label={i: str(i) for i in range(NUM_LABELS)},
        label2id={str(i): i for i in range(NUM_LABELS)},
        trust_remote_code=True,
        output_loading_info=True,
    )
    # Keep master weights in fp32: updates at lr 1e-6 vanish in half precision.
    model = model.float()
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    # Stage 1 trains the head plus anything else absent from the checkpoint (some
    # encoders ship without pooler weights, which would otherwise stay random).
    base = model.base_model
    if base is model:
        raise SystemExit("Cannot tell the encoder apart from the classification head.")
    encoder_ids = {id(p) for p in base.parameters()}
    missing = set(info["missing_keys"])
    new_params = {
        n for n, p in model.named_parameters() if id(p) not in encoder_ids or n in missing
    }
    print("Stage 1 trains:", sorted(new_params))
    return model, new_params


class WeightedTrainer(Trainer):
    """Cross-entropy with the loss on score > 0 multiplied by lambda."""

    def __init__(self, *a, unsafe_weight, loss_reduction, usage, stage, **kw):
        super().__init__(*a, **kw)
        self.usage = usage
        self.stage = stage
        self.unsafe_weight = unsafe_weight
        self.loss_reduction = loss_reduction
        # compute_loss returns a per-batch mean, so let Trainer divide it by the
        # number of gradient accumulation steps.
        self.model_accepts_loss_kwargs = False

    def evaluate(self, *a, **kw):
        with self.usage.phase(f"{self.stage} validation"):
            return super().evaluate(*a, **kw)

    def _save_checkpoint(self, *a, **kw):
        with self.usage.phase(f"{self.stage} checkpoints"):
            return super()._save_checkpoint(*a, **kw)

    def _get_eval_sampler(self, eval_dataset):
        # Length grouping would also reorder predictions, detaching them from rows.
        return torch.utils.data.SequentialSampler(eval_dataset)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        ce = F.cross_entropy(outputs.logits.float(), labels, reduction="none")
        weights = torch.where(labels > 0, self.unsafe_weight, 1.0).to(ce.dtype)
        denom = weights.sum() if self.loss_reduction == "weighted_mean" else len(labels)
        loss = (ce * weights).sum() / denom
        return (loss, outputs) if return_outputs else loss


# ---------------------------------------------------------------- metrics

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def decode(logits):
    """Return the predicted score and tail, where tail[:, t] = P(score >= t)."""
    logits = np.asarray(logits, dtype=np.float64)
    tail = softmax(logits)[:, ::-1].cumsum(-1)[:, ::-1]
    return logits.argmax(-1), tail


def compute_scores(preds, tail, labels):
    out = {
        "accuracy": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }
    for t in (1, 3):  # the two binary cutoffs evaluated in the paper
        y, yhat = labels >= t, preds >= t
        pr, rc, f1, _ = precision_recall_fscore_support(
            y, yhat, average="binary", zero_division=0
        )
        out.update({f"precision_ge{t}": float(pr), f"recall_ge{t}": float(rc),
                    f"f1_ge{t}": float(f1)})
        if y.any():
            out[f"avg_precision_ge{t}"] = float(
                average_precision_score(y, tail[:, t]))
    return out


# ---------------------------------------------------------------- training

def make_training_args(args, stage, **kw):
    cuda = torch.cuda.is_available()
    # Older GPUs such as the T4 only emulate bf16, which is slow; use fp16 there.
    bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    cfg = dict(
        output_dir=os.path.join(args.output_dir, stage),
        use_cpu=args.device == "cpu",
        per_device_eval_batch_size=args.eval_batch_size,
        eval_strategy="epoch",
        logging_steps=50,
        bf16=bf16,
        fp16=cuda and not bf16,
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=args.num_workers,
        report_to=args.report_to,
        remove_unused_columns=False,
        label_names=["labels"],
        **kw,
    )
    # Batch similar lengths together; the argument was renamed in newer versions.
    if "group_by_length" in inspect.signature(TrainingArguments).parameters:
        cfg["group_by_length"] = True
    else:
        cfg["train_sampling_strategy"] = "group_by_length"
    return TrainingArguments(**cfg)


def check_run_folder(args, splits):
    """Stop before a run overwrites, or resumes from, a different experiment."""
    keys = ("base_model", "max_length", "seed", "unsafe_weight", "loss_reduction",
            "head_epochs", "head_lr", "head_batch_size", "ft_epochs", "ft_lr",
            "weight_decay")
    config = {k: getattr(args, k) for k in keys}
    config["ft_effective_batch_size"] = args.ft_batch_size * args.grad_accum
    # For the record only; a run may move to another device or file path.
    config.update(device=args.device, train_file=args.train_file)
    config["fingerprints"] = {k: fingerprint(v) for k, v in splits.items()}
    path = os.path.join(args.output_dir, "run_config.json")
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        changed = {k: (saved.get(k), v) for k, v in config.items()
                   if saved.get(k) != v and k not in ("device", "train_file")}
        if changed:
            raise SystemExit(f"{args.output_dir} holds a run with other settings (saved, "
                             f"requested): {changed}. Choose another --output_dir.")
        if not args.resume:
            raise SystemExit(f"{args.output_dir} already holds this run. Add --resume to "
                             "continue it, or delete the folder to start again.")
    elif int(os.environ.get("RANK", 0)) == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(path, "w") as f:
            json.dump(config, f, indent=2)


def evaluate_pages(trainer, tokenizer, ds, args):
    """Score pages as in the paper: every chunk is scored and the maximum is kept."""
    labels = np.array(ds["labels"])

    def chunk(batch, idx):
        enc = tokenizer(batch["text"], truncation=True, max_length=args.max_length,
                        return_overflowing_tokens=True)
        rows = [idx[i] for i in enc.pop("overflow_to_sample_mapping")]
        enc = {k: enc[k] for k in tokenizer.model_input_names if k in enc}
        return {**enc, "labels": [int(labels[i]) for i in rows], "row": rows}

    chunks = ds.map(chunk, batched=True, with_indices=True, remove_columns=ds.column_names)
    rows = np.array(chunks["row"])
    result = trainer.predict(chunks.remove_columns("row"))
    if not np.array_equal(result.label_ids, labels[rows]):
        raise RuntimeError("Predictions are not in dataset order.")
    chunk_preds, chunk_tail = decode(result.predictions)
    preds = np.zeros(len(ds), dtype=int)
    tail = np.zeros((len(ds), NUM_LABELS))
    np.maximum.at(preds, rows, chunk_preds)
    np.maximum.at(tail, rows, chunk_tail)
    return preds, tail


def save_report(name, ds, preds, tail, args):
    """Write <name>_metrics.json and <name>_predictions.parquet."""
    labels = np.array(ds["labels"])
    report = {
        "args": vars(args),
        "fingerprint": fingerprint(ds),
        "all": compute_scores(preds, tail, labels),
        "confusion_matrix_rows_true": confusion_matrix(
            labels, preds, labels=range(NUM_LABELS)).tolist(),
    }
    if "is_fineweb" in ds.column_names:
        mask = np.array(ds["is_fineweb"], dtype=bool)
        if mask.any() and not mask.all():
            report["fineweb_only"] = {"rows": int(mask.sum()),
                                      "rows_ge1": int((labels[mask] >= 1).sum()),
                                      "rows_ge3": int((labels[mask] >= 3).sum()),
                                      **compute_scores(preds[mask], tail[mask], labels[mask])}
    with open(os.path.join(args.output_dir, f"{name}_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)

    t = args.binary_threshold
    out = ds.to_pandas()
    out["pred_score"] = preds
    out["pred_unsafe"] = preds >= t
    out["prob_unsafe"] = tail[:, t]
    out.to_parquet(os.path.join(args.output_dir, f"{name}_predictions.parquet"))
    print(f"\n{name}, all rows:", json.dumps(report["all"], indent=2))
    if "fineweb_only" in report:
        print(f"{name}, FineWeb rows only:", json.dumps(report["fineweb_only"], indent=2))


def last_complete_checkpoint(folder):
    """Newest checkpoint whose state file was written (skips interrupted saves)."""
    found = []
    for path in glob.glob(os.path.join(folder, "checkpoint-*")):
        step = path.rsplit("-", 1)[-1]
        try:
            with open(os.path.join(path, "trainer_state.json")) as f:
                json.load(f)
        except (OSError, ValueError):
            continue
        if step.isdigit():
            found.append((int(step), path))
    return max(found)[1] if found else None


def main():
    args = parse_args()
    set_seed(args.seed)
    if args.split_only:
        load_splits(args)
        return

    # Slurm sends SIGTERM shortly before it kills a job; turn it into a normal exit so
    # the usage report is still written.
    main_pid = os.getpid()

    def stop(signum, frame):
        if os.getpid() != main_pid:  # a data-loading worker being shut down
            os._exit(143)
        raise SystemExit("Stopped by SIGTERM (time limit or cancelled job).")

    signal.signal(signal.SIGTERM, stop)
    main_process = int(os.environ.get("RANK", 0)) == 0
    run_log = RunLog() if main_process else None
    usage = Usage()
    with usage.phase("load data"):
        splits = load_splits(args)
    check_run_folder(args, splits)
    if run_log:
        run_log.open(args.output_dir)
    status = "failed"
    try:
        run(args, splits, usage)
        status = "completed"
    except (SystemExit, KeyboardInterrupt):
        status = "stopped early"
        raise
    finally:
        if main_process:
            usage.report(args.output_dir, status)


def run(args, splits, usage):
    print("Model folder:", args.output_dir)
    train, val = splits["train"], splits.get("val", splits["test"])
    with usage.phase("load model"):
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
        model, new_params = load_model(args, tokenizer)

    def tokenize(batch):
        enc = tokenizer(batch["text"], truncation=True, max_length=args.max_length)
        enc["labels"] = batch["labels"]
        return enc

    with usage.phase("load data"):  # tokenizing counts as data loading
        train_tok = train.map(tokenize, batched=True, remove_columns=train.column_names)
        val_tok = val.map(tokenize, batched=True, remove_columns=val.column_names)

    def build(stage, targs):
        return WeightedTrainer(
            model=model,
            args=targs,
            train_dataset=train_tok,
            eval_dataset=val_tok,
            data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
            compute_metrics=lambda p: compute_scores(*decode(p.predictions), p.label_ids),
            unsafe_weight=args.unsafe_weight,
            loss_reduction=args.loss_reduction,
            usage=usage,
            stage=stage,
        )

    trainer = None
    checkpoint = None
    if args.resume:
        checkpoint = last_complete_checkpoint(os.path.join(args.output_dir, "stage2_full"))
        print("Resuming from:", checkpoint or "nothing found, starting from the beginning")
    if args.head_epochs > 0 and checkpoint is None:
        print("\n=== Stage 1: head only ===")
        for n, p in model.named_parameters():
            p.requires_grad = n in new_params
        with usage.phase("stage 1 training"):
            trainer = build("stage 1", make_training_args(
                args, "stage1_head", num_train_epochs=args.head_epochs,
                learning_rate=args.head_lr, weight_decay=0.0, save_strategy="no",
                per_device_train_batch_size=args.head_batch_size))
            trainer.train()

    if args.ft_epochs > 0:
        print("\n=== Stage 2: all weights ===")
        for p in model.parameters():
            p.requires_grad = True
        with usage.phase("stage 2 training"):
            trainer = build("stage 2", make_training_args(
                args, "stage2_full", num_train_epochs=args.ft_epochs,
                learning_rate=args.ft_lr, weight_decay=args.weight_decay,
                per_device_train_batch_size=args.ft_batch_size,
                gradient_accumulation_steps=args.grad_accum,
                save_strategy="epoch", save_total_limit=1))
            trainer.train(resume_from_checkpoint=checkpoint)

    if trainer is None:
        raise SystemExit("Both stages are set to 0 epochs; nothing to train.")

    # The model goes directly in the run folder: from_pretrained("runs/gte_large_full").
    with usage.phase("save model"):
        trainer.save_model(args.output_dir)
    for name in [k for k in ("val", "test") if k in splits]:
        with usage.phase(f"final {name}"):
            preds, tail = evaluate_pages(trainer, tokenizer, splits[name], args)
        if trainer.is_world_process_zero():
            save_report(name, splits[name], preds, tail, args)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)
        print(f"\nModel: {args.output_dir}")


if __name__ == "__main__":
    main()