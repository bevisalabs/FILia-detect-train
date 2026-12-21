"""M6 diagnostic: does the network use its batch siblings through BatchNorm?

``python -m train.m6_jpeg_stego --eval-only --eval-ckpt <ckpt>[,<ckpt>...] ...`` loads each
checkpoint (``best.pt`` or ``ckpt/last.pt``; a local path or an ``s3://`` URI) and scores one fixed
subset per split (``--eval-split``, ``--eval-samples`` each) four times, at the training batch size
and without D4 augmentation:

  a  eval mode (running BN statistics), grouped batches (each cover next to its stego, as
     training did until 2026-12-21: shards in a fixed order, cover groups shuffled inside each
     shard; training now shuffles samples individually, ``--shuffle-shards``);
  b  BN in train mode (batch statistics; no weight or running-stat updates), grouped batches;
  c  BN in train mode, samples shuffled individually (siblings separated);
  d  eval mode, shuffled (must equal a: a check of the harness).

Only BatchNorm layers switch to batch statistics in b and c; dropout and stochastic depth stay
off. Every mode scores the same samples. If b is far above a and c on train (and the gap grows
with the epochs), the network relies on its batch siblings; if a is high on train but low on val,
it is ordinary overfitting.

Writes ``diag-bn.json`` and ``diag-bn.md`` to ``<run-dir>/diag/`` and, if given, to
``--eval-out`` (an ``s3://`` prefix or a local directory). Single process only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from fdtlib import shards as sh
from fdtlib.metrics import detection_metrics
from train import m6_dist as m6d
from train import m6_jpeg_stego as m6

MODES = {  # name: (BN batch statistics, grouped order)
    "a_eval_grouped": (False, True),
    "b_bntrain_grouped": (True, True),
    "c_bntrain_shuffled": (True, False),
    "d_eval_shuffled": (False, False),
}


def _split_s3(uri: str) -> tuple[str, str]:
    assert uri.startswith("s3://"), uri
    bucket, _, key = uri[5:].partition("/")
    return bucket, key


def fetch(spec: str, dest_dir: Path) -> Path:
    """A local checkpoint path, or an s3:// URI downloaded into ``dest_dir``."""
    if not spec.startswith("s3://"):
        return Path(spec)
    import boto3

    bucket, key = _split_s3(spec)
    dest = dest_dir / key.replace("/", "__")
    if not dest.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        boto3.client("s3").download_file(bucket, key, str(dest))
    return dest


def ckpt_label(spec: str) -> str:
    return Path(spec.rstrip("/")).stem


def pick_subset(paths: list[Path], n: int, batch: int, groups_per_shard: int, seed: int,
                total: int = 0):
    """A fixed subset of whole cover groups: shards in a seeded order, up to ``groups_per_shard``
    random groups from each (more if ``total``, the split's size, says that many shards cannot
    reach ``n``: n/total of each shard's groups plus 10 %), until ``n`` samples; trimmed to a multiple of ``batch`` (the last
    group may lose members). Returns the arrays and the grouped order (shard by shard, groups
    shuffled inside each shard, as ShardStream did in training until 2026-12-21)."""
    rng = random.Random(seed)
    order = list(range(len(paths)))
    rng.shuffle(order)
    parts: dict[str, list] = {"y": [], "qt": [], "label": []}
    grouped: list[np.ndarray] = []
    have = 0
    for i in order:
        if have >= n:
            break
        d = sh.read_shard(paths[i])
        m = len(d["label"])
        _, start = np.unique(d["cover_id"], return_index=True)
        bounds = np.sort(start).tolist() + [m]
        groups = [np.arange(a, b) for a, b in itertools.pairwise(bounds)]
        rng.shuffle(groups)
        k = groups_per_shard
        if total > 0:
            k = max(k, math.ceil(len(groups) * min(1.0, 1.1 * n / total)))
        take = groups[:k]
        idx = np.concatenate(take)
        for k in parts:
            parts[k].append(d[k][idx])
        grouped.append(np.arange(have, have + len(idx)))
        have += len(idx)
    data = {k: np.concatenate(v) for k, v in parts.items()} if have else {}
    total = min(n, have)
    if total >= batch:
        total -= total % batch
    data = {k: v[:total] for k, v in data.items()}
    grouped_order = np.concatenate(grouped)[:total] if grouped else np.zeros(0, np.int64)
    return data, grouped_order


def set_bn_batch_stats(model: torch.nn.Module, on: bool) -> list:
    """eval() everywhere; with ``on``, BatchNorm layers use batch statistics (train mode) with
    momentum 0, so their running statistics do not move. Returns the saved momenta."""
    model.eval()
    saved = []
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            saved.append((mod, mod.momentum))
            if on:
                mod.train()
                mod.momentum = 0.0
    return saved


@torch.no_grad()
def score(model, data, order, batch, tf, amp_dtype, bn_batch_stats: bool):
    """Per-sample p_stego and log-softmax rows, indexed like ``data``."""
    n = len(order)
    p = np.zeros(n, np.float64)
    logp = None
    buffers = {k: v.clone() for k, v in model.state_dict().items()}
    saved = set_bn_batch_stats(model, bn_batch_stats)
    try:
        for i in range(0, n, batch):
            idx = order[i : i + batch]
            x, _ = tf({k: data[k][idx] for k in ("y", "qt", "label")}, augment=False)
            with torch.autocast(tf.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = m6.split_out(model(x))[0]
            lp = logits.float().log_softmax(1).cpu().numpy()
            if logp is None:
                logp = np.zeros((n, lp.shape[1]), np.float32)
            logp[idx] = lp
            p[idx] = 1 - np.exp(lp[:, 0])
    finally:
        for mod, mom in saved:
            mod.momentum = mom
        model.eval()
    after = model.state_dict()
    for k, v in buffers.items():  # running stats untouched (momentum 0); restore to be sure
        if v.dtype.is_floating_point and not torch.equal(v, after[k]):
            raise RuntimeError(f"diagnostic changed {k}")
    model.load_state_dict(buffers)
    return p, logp


def summarise(p, logp, labels, classes, task, cw) -> dict:
    out = detection_metrics(p, labels, classes)
    tgt = labels.astype(np.int64)
    if task == "binary":
        tgt = (tgt > 0).astype(np.int64)
    nll = -logp[np.arange(len(tgt)), tgt]
    w = np.asarray(cw, np.float64)[tgt]
    out["loss"] = float(nll.mean())
    out["loss_weighted"] = float((nll * w).sum() / w.sum())  # = training loss definition
    out["acc"] = float((logp.argmax(1) == tgt).mean())
    return out


def markdown(res: dict) -> str:
    classes = res["dataset_classes"][1:]
    cols = ["auc"] + [f"auc_{c}" for c in classes] + ["loss_weighted", "acc"]
    lines = [f"# M6 BatchNorm sibling diagnostic ({res['dataset']})", "",
             f"Batch {res['batch_size']}, no augmentation, {res['amp']}; "
             f"subset sizes: {res['subset_sizes']}. Modes: a = eval/grouped, "
             "b = BN-train/grouped, c = BN-train/shuffled, d = eval/shuffled.", "",
             "| ckpt | epoch | split | mode | " + " | ".join(cols) + " |",
             "|" + "---|" * (4 + len(cols))]
    for r in res["rows"]:
        vals = [f"{r[c]:.4f}" if isinstance(r.get(c), float) else "-" for c in cols]
        lines.append(f"| {r['ckpt']} | {r['epoch']} | {r['split']} | {r['mode']} | "
                     + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def run(args) -> int:
    t0 = time.time()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp]
    if amp_dtype is torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        amp_dtype = torch.float16
    torch.backends.cudnn.benchmark = True
    out_dir = args.run_dir / "diag"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = sh.load_index(args.data)
    classes = index["classes"]
    tf = m6.GpuTransform(device)
    splits = [s for s in args.eval_split.split(",") if s]
    subsets = {}
    for k, split in enumerate(splits):
        paths = [args.data / s["path"] for s in sh.shards_of(index, split)]
        data, grouped = pick_subset(paths, args.eval_samples, args.batch_size,
                                    args.eval_groups_per_shard, args.seed + k,
                                    total=int(index["splits"].get(split, 0)))
        shuffled = np.random.default_rng(args.seed + 100 + k).permutation(len(grouped))
        subsets[split] = (data, {True: grouped, False: shuffled})
        print(f"[diag] {split}: {len(grouped)} samples "
              f"({np.bincount(data['label'], minlength=len(classes)).tolist()} per class)",
              flush=True)

    res = {"dataset": args.data.name, "dataset_sha256": index.get("content_sha256"),
           "dataset_classes": classes, "batch_size": args.batch_size, "amp": args.amp,
           "subset_sizes": {s: len(v[1][True]) for s, v in subsets.items()},
           "seed": args.seed, "ckpts": {}, "rows": []}
    for spec in [c for c in args.eval_ckpt.split(",") if c]:
        label = ckpt_label(spec)
        c = torch.load(fetch(spec, out_dir / "ckpt"), map_location="cpu", weights_only=False)
        cargs = c.get("args") or {}
        epoch = c["epoch"] + 1 if "epoch" in c else c.get("state", {}).get("epoch")
        task = cargs.get("task", "multiclass")
        mclasses = c.get("classes") or m6.model_classes(task, classes)
        margs = argparse.Namespace(model=cargs.get("model", args.model), pretrained=False,
                                   dropout=cargs.get("dropout", 0.0),
                                   drop_path=cargs.get("drop_path", 0.0),
                                   stem_stride=cargs.get("stem_stride", args.stem_stride),
                                   payload_head=cargs.get("payload_head", False))
        model = m6.build_model(margs, len(mclasses))
        model.load_state_dict(m6d.strip_module(c["model"]))
        model = model.to(device).to(memory_format=torch.channels_last).eval()
        cw = m6.class_weights(task, classes, m6.train_counts(index))
        res["ckpts"][label] = {"spec": spec, "epochs_completed": epoch, "task": task,
                               "stem_stride": margs.stem_stride, "model": margs.model}
        for split, (data, orders) in subsets.items():
            for mode, (bn, grouped) in MODES.items():
                t1 = time.time()
                p, logp = score(model, data, orders[grouped], args.batch_size, tf, amp_dtype, bn)
                row = {"ckpt": label, "epoch": epoch, "split": split, "mode": mode,
                       **summarise(p, logp, data["label"], classes, task, cw),
                       "seconds": round(time.time() - t1, 1)}
                res["rows"].append(row)
                print(f"[diag] {json.dumps(row)}", flush=True)
        del model
    res["seconds"] = round(time.time() - t0, 1)
    (out_dir / "diag-bn.json").write_text(json.dumps(res, indent=1))
    (out_dir / "diag-bn.md").write_text(markdown(res))
    print(markdown(res), flush=True)
    if args.eval_out:
        for name in ("diag-bn.json", "diag-bn.md"):
            if args.eval_out.startswith("s3://"):
                import boto3

                bucket, key = _split_s3(args.eval_out.rstrip("/") + "/" + name)
                boto3.client("s3").upload_file(str(out_dir / name), bucket, key)
            else:
                dest = Path(args.eval_out)
                dest.mkdir(parents=True, exist_ok=True)
                (dest / name).write_bytes((out_dir / name).read_bytes())
        print(f"[diag] results in {args.eval_out}", flush=True)
    return 0
