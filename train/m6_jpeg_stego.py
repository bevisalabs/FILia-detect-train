"""M6 – JPEG steganalysis CNN. GPU stage: pure learning, nothing else.

Input: shards from prep/ (int16 DCT coefficients); training samples are shuffled individually
across ``--shuffle-shards`` shards, so no cover sits next to its stego versions in a batch. On
the GPU each batch is dequantised and inverse-DCT'd without rounding (one batched 8x8 matmul), augmented with the 8 flips/rotations
that keep the JPEG grid, and fed to a timm EfficientNet-B0 (ImageNet-pretrained, 1 input
channel). Classes (``--task multiclass``, the default): cover + one class per stego method;
``--task binary``: cover vs. stego (every method is class 1). Either way the detection score is
``p_stego = 1 - p(cover)`` and the metrics score each method's samples against the covers.

Regularisation and cost control: ``--drop-path`` (stochastic depth, timm ``drop_path_rate``),
``--dropout``, ``--weight-decay``, and ``--early-stop-patience`` (stop when val AUC has not
improved by ``--early-stop-min-delta`` for N epochs; the end-of-training steps run as usual).

Spot-friendly:
  * a full checkpoint (model, optimiser, scheduler, scaler, position in the epoch) is written
    every ``--ckpt-minutes`` and uploaded to ``--s3-run`` in the background;
  * on start it resumes from the local or S3 checkpoint automatically;
  * if ``--stop-file`` appears (run_train.sh creates it on a Spot interruption notice) it
    checkpoints synchronously and exits with code 3.

At the end: test metrics with the best checkpoint, ONNX export (export/onnx_export.py), upload,
and a ``DONE.json`` marker in S3 so the launcher does not relaunch a finished run.

Multi-GPU (one machine): ``torchrun --nproc_per_node=N -m train.m6_jpeg_stego ...`` (train/run_train.sh
does this when nvidia-smi lists more than one GPU). DDP over NCCL; ``--batch-size`` is per GPU,
the global batch is ``batch-size × N`` (optionally ``--lr-scale linear``). The shards are unpacked
once into ``--cache-dir`` and memory-mapped (train/m6_dist.py); rank r trains on slice r of every
global batch of the single-process sample order. Rank 0 logs, checkpoints (without the DDP
``module.`` prefix, so any world size resumes), uploads, computes the metrics from the gathered
predictions and exports ONNX. Every rank honours the stop file (agreed every ``--sync-every``
steps).

Local CPU smoke test:
    uv run --group train --group export python -I -m train.m6_jpeg_stego \
        --data /tmp/fdt-smoke/ds --run-dir /tmp/fdt-smoke/run --epochs 1 --batch-size 8 \
        --no-pretrained --device cpu --amp none
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fdtlib import dct
from fdtlib import manifest as mf
from fdtlib import shards as sh
from fdtlib.metrics import detection_metrics
from train import m6_dist as m6d

EXIT_INTERRUPTED = 3


# --------------------------------------------------------------------------- S3 sync
class S3Run:
    """Uploads/downloads run artefacts under s3://bucket/prefix. No-op without a URI."""

    def __init__(self, uri: str | None):
        self.uri = uri.rstrip("/") if uri else None
        self._q: queue.Queue = queue.Queue()
        self._t = None
        if self.uri:
            import boto3

            assert self.uri.startswith("s3://"), self.uri
            self.bucket, _, self.prefix = self.uri[5:].partition("/")
            self.s3 = boto3.client("s3")
            self._t = threading.Thread(target=self._worker, daemon=True)
            self._t.start()

    def _key(self, name: str) -> str:
        return f"{self.prefix}/{name}" if self.prefix else name

    def _worker(self):
        while True:
            local, name = self._q.get()
            try:
                self.s3.upload_file(str(local), self.bucket, self._key(name))
            except Exception as e:  # keep training; next checkpoint retries
                print(f"[s3] upload {name} failed: {e}", file=sys.stderr)
            self._q.task_done()

    def put(self, local: Path, name: str, wait: bool = False):
        if not self.uri:
            return
        if wait:
            self._q.join()
            self.s3.upload_file(str(local), self.bucket, self._key(name))
        else:
            self._q.put((local, name))

    def get(self, name: str, local: Path) -> bool:
        if not self.uri:
            return False
        try:
            self.s3.download_file(self.bucket, self._key(name), str(local))
            return True
        except Exception:
            return False

    def flush(self):
        if self.uri:
            self._q.join()


# --------------------------------------------------------------------------- data
class ShardStream:
    """Background thread: shards -> fixed-size batches of numpy arrays.

    Training (``shuffle=True``): the shards in a seeded order, taken ``shuffle_shards`` at a time
    (a shuffle window); the samples of a window are shuffled individually
    (:func:`train.m6_dist.window_order`), so the versions of one cover land in different batches
    (at most ``m6_dist.MAX_SIBLINGS`` in one). The next window is read while the current one is
    emitted. Evaluation (``shuffle=False``): shards and samples in their natural order, the last
    batch may be short.

    Each batch carries ``shards_done``: how many shards of this epoch were fully emitted before
    it (training: the shards of the windows before the one the batch ends in). Resuming skips
    that many shards, rounded down to a whole window (at most one window is seen twice).
    """

    def __init__(self, paths, batch_size, shuffle, seed, epoch, skip_shards=0, prefetch=8,
                 shuffle_shards=m6d.SHUFFLE_SHARDS):
        order = list(range(len(paths)))
        self.k_win = max(1, int(shuffle_shards))
        if shuffle:
            order = m6d.shard_order(len(paths), seed, epoch)
            skip_shards = m6d.window_start(skip_shards, self.k_win)
        self.paths = [paths[i] for i in order][skip_shards:]
        self.skip = skip_shards
        self.bs, self.shuffle, self.seed, self.epoch = batch_size, shuffle, seed, epoch
        self.q: queue.Queue = queue.Queue(prefetch)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            if self.shuffle:
                self._run_mixed()
            else:
                self._run_plain()
        except Exception as e:
            self.q.put(e)
        self.q.put(None)

    def _run_plain(self):
        buf: dict[str, list] = {"y": [], "qt": [], "label": []}
        nbuf, done = 0, self.skip
        for k, p in enumerate(self.paths):
            d = sh.read_shard(p)
            for key in buf:
                buf[key].append(d[key])
            nbuf += len(d["label"])
            while nbuf >= self.bs:
                batch = {key: np.concatenate(v) for key, v in buf.items()}
                out = {key: v[: self.bs] for key, v in batch.items()}
                out["shards_done"] = done
                self.q.put(out)
                buf = {key: [v[self.bs :]] for key, v in batch.items()}
                nbuf -= self.bs
            done = self.skip + k + 1
        if nbuf:  # keep the tail for evaluation
            batch = {key: np.concatenate(v) for key, v in buf.items()}
            batch["shards_done"] = done
            self.q.put(batch)

    def _run_mixed(self):
        keys = ("y", "qt", "label")
        windows = [self.paths[i:i + self.k_win] for i in range(0, len(self.paths), self.k_win)]
        w0 = self.skip // self.k_win
        carry: dict[str, np.ndarray] | None = None
        with ThreadPoolExecutor(2) as pool:
            futs = [pool.submit(sh.read_shard, p) for p in windows[0]] if windows else []
            for w, _ in enumerate(windows):
                parts = [f.result() for f in futs]
                futs = ([pool.submit(sh.read_shard, p) for p in windows[w + 1]]
                        if w + 1 < len(windows) else [])
                ncarry = 0 if carry is None else len(carry["label"])
                perm = m6d.window_order([d["cover_id"] for d in parts], self.seed, self.epoch,
                                        w0 + w, self.bs, ncarry)
                # window position -> (shard of the window, row); gathered per batch, no copy of
                # the whole window
                src = np.concatenate([np.full(len(d["label"]), i, np.int64)
                                      for i, d in enumerate(parts)])[perm]
                row = np.concatenate([np.arange(len(d["label"]), dtype=np.int64)
                                      for d in parts])[perm]

                def take(a, b, parts=parts, src=src, row=row):
                    s, r = src[a:b], row[a:b]
                    out = {k: np.empty((b - a, *parts[0][k].shape[1:]), parts[0][k].dtype)
                           for k in keys}
                    for i in np.unique(s):
                        m = s == i
                        for k in keys:
                            out[k][m] = parts[i][k][r[m]]
                    return out

                done = self.skip + w * self.k_win
                n, pos = len(perm), 0
                if carry is not None:
                    pos = min(self.bs - ncarry, n)
                    head = take(0, pos)
                    carry = {k: np.concatenate([carry[k], head[k]]) for k in keys}
                    if len(carry["label"]) == self.bs:
                        self.q.put({**carry, "shards_done": done})
                        carry = None
                while carry is None and pos + self.bs <= n:
                    self.q.put({**take(pos, pos + self.bs), "shards_done": done})
                    pos += self.bs
                if carry is None and pos < n:
                    carry = take(pos, n)
                del parts, take

    def __iter__(self):
        while (item := self.q.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item


class GpuTransform:
    def __init__(self, device):
        self.d = torch.as_tensor(dct.dct_matrix(), dtype=torch.float32, device=device)
        self.device = device

    def __call__(self, batch, augment: bool):
        if isinstance(batch["y"], torch.Tensor):  # IndexedStream: (pinned) int16/float32/int64
            y = batch["y"].to(self.device, non_blocking=True).float()
            qt = batch["qt"].to(self.device, non_blocking=True)
        else:
            y = torch.from_numpy(batch["y"]).to(self.device, non_blocking=True).float()
            qt = torch.from_numpy(batch["qt"].astype(np.float32)).to(self.device, non_blocking=True)
        coef = y * qt[:, None, None]  # (B, bh, bw, 8, 8) * (B, 1, 1, 8, 8)
        x = dct.idct_blocks_torch(coef, self.d)  # (B, 1, H, W)
        if augment:  # D4 group: flips + transpose keep the 8x8 grid aligned for H = W
            b = x.shape[0]
            m = torch.rand(b, 3, device=self.device) < 0.5
            x = torch.where(m[:, 0, None, None, None], x.flip(-1), x)
            x = torch.where(m[:, 1, None, None, None], x.flip(-2), x)
            x = torch.where(m[:, 2, None, None, None], x.transpose(-1, -2), x)
        if isinstance(batch["label"], torch.Tensor):
            label = batch["label"].to(self.device, non_blocking=True)
        else:
            label = torch.from_numpy(batch["label"].astype(np.int64)).to(self.device)
        return x.contiguous(memory_format=torch.channels_last), label


# --------------------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate(model, paths, tf, args, classes, amp_dtype):
    model.eval()
    ps, ls = [], []
    for batch in ShardStream(paths, args.batch_size * 2, shuffle=False, seed=0, epoch=0):
        x, y = tf(batch, augment=False)
        with torch.autocast(tf.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        prob = logits.float().softmax(1)
        ps.append((1 - prob[:, 0]).cpu().numpy())
        ls.append(y.cpu().numpy())
    model.train()
    if not ps:
        return {"n": 0}
    return detection_metrics(np.concatenate(ps), np.concatenate(ls), classes)


@torch.no_grad()
def evaluate_dist(model, ss, tf, args, classes, amp_dtype, dd, pin=False):
    """Like :func:`evaluate`, on the unpacked shards: every rank scores a contiguous share, the
    predictions are gathered in rank order (= natural order) and rank 0 computes the metrics.
    Other ranks return ``{}``."""
    model.eval()
    ps, ls = [], []
    batches = m6d.eval_batches(ss, args.batch_size * 2, dd.world, dd.rank)
    for batch in m6d.IndexedStream(ss, batches, args.loader_threads, pin=pin):
        x, y = tf(batch, augment=False)
        with torch.autocast(tf.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        prob = logits.float().softmax(1)
        ps.append((1 - prob[:, 0]).cpu().numpy())
        ls.append(y.cpu().numpy())
    model.train()
    p = np.concatenate(ps) if ps else np.zeros(0, np.float32)
    lab = np.concatenate(ls) if ls else np.zeros(0, np.int64)
    p, lab = dd.gather_cat(p), dd.gather_cat(lab)
    if not dd.main:
        return {}
    if len(p) == 0:
        return {"n": 0}
    return detection_metrics(p, lab, classes)


# --------------------------------------------------------------------------- task / early stop
BINARY_CLASSES = ["cover", "stego"]


def model_classes(task: str, classes: list[str]) -> list[str]:
    """Output classes of the network: the dataset classes, or cover/stego for the binary task."""
    return list(BINARY_CLASSES) if task == "binary" else list(classes)


def train_targets(label: torch.Tensor, task: str) -> torch.Tensor:
    """Loss targets from the dataset labels (0 = cover, 1.. = stego methods). Binary: every
    method -> 1. The evaluation keeps the dataset labels (per-method AUC)."""
    return (label > 0).long() if task == "binary" else label


def class_weights(task: str, classes: list[str], counts: dict[str, int] | None = None) -> list[float]:
    """Cross-entropy class weights that give cover and stego the same total weight.

    multiclass: cover weighs (number of methods), every method 1 (one cover per group).
    binary: cover weighs n_stego / n_cover from the train counts of dataset.json (3 with the
    usual 1 cover : 3 stego groups); without counts, the number of methods.
    """
    n_methods = max(1, len(classes) - 1)
    if task != "binary":
        return [float(n_methods)] + [1.0] * n_methods
    ratio = float(n_methods)
    if counts:
        n_cover = counts.get(classes[0], 0)
        n_stego = sum(v for k, v in counts.items() if k != classes[0])
        if n_cover > 0 and n_stego > 0:
            ratio = n_stego / n_cover
    return [ratio, 1.0]


def train_counts(index: dict) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in index["shards"]:
        if s.get("split") == "train":
            for k, v in (s.get("counts") or {}).items():
                out[k] = out.get(k, 0) + int(v)
    return out


def early_stop_update(state: dict, score: float, patience: int, min_delta: float) -> bool:
    """Record one epoch's val AUC in ``state`` (``es_best``, ``es_bad_epochs``) and return
    whether training should stop. The state lives in the checkpoint, so it survives a resume.

    An epoch counts as an improvement if its score beats the best so far by more than
    ``min_delta`` (the first valid score always does); NaN never does. Stop after ``patience``
    epochs in a row without improvement; ``patience <= 0`` never stops.
    """
    best = state.get("es_best")
    if not math.isnan(score) and (best is None or score > best + min_delta):
        state["es_best"] = score
        state["es_bad_epochs"] = 0
    else:
        state["es_bad_epochs"] = state.get("es_bad_epochs", 0) + 1
    return patience > 0 and state["es_bad_epochs"] >= patience


def effective_settings(args, lr_base: float, warmup_steps: int, cw: list[float]) -> dict:
    """The training settings that matter for comparing runs (metrics.json, model_card.json)."""
    return {"task": args.task, "model": args.model, "stem_stride": args.stem_stride,
            "epochs": args.epochs, "lr": args.lr, "lr_effective": lr_base,
            "lr_scale": args.lr_scale, "warmup_epochs": args.warmup_epochs,
            "warmup_steps": warmup_steps, "weight_decay": args.weight_decay,
            "dropout": args.dropout, "drop_path": args.drop_path,
            "label_smoothing": args.label_smoothing, "class_weights": cw,
            "early_stop_patience": args.early_stop_patience,
            "early_stop_min_delta": args.early_stop_min_delta,
            "sample_order": {"shuffle_shards": getattr(args, "shuffle_shards", None),
                             "max_siblings_per_batch": m6d.MAX_SIBLINGS}}


# --------------------------------------------------------------------------- model
def build_model(args, n_classes: int):
    import timm

    model = timm.create_model(args.model, pretrained=args.pretrained, num_classes=n_classes,
                              in_chans=1, drop_rate=args.dropout,
                              drop_path_rate=getattr(args, "drop_path", 0.0) or 0.0)
    if args.stem_stride == 1 and hasattr(model, "conv_stem"):
        model.conv_stem.stride = (1, 1)  # ALASKA2 trick: keep high-frequency detail, ~4x FLOPs
    return model


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


# --------------------------------------------------------------------------- main
def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="dataset dir with dataset.json")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--s3-run", default=os.environ.get("FDT_S3_RUN"), help="s3://bucket/prefix/runs/<id>")
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stem-stride", type=int, default=2, choices=(1, 2))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64,
                    help="per GPU (process); the global batch is batch-size x world size")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-scale", choices=("none", "linear"), default="none",
                    help="linear: lr x global batch / --lr-base-batch (multi-GPU); none: lr as given")
    ap.add_argument("--lr-base-batch", type=int, default=64,
                    help="global batch at which --lr applies unchanged with --lr-scale linear")
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--drop-path", type=float, default=0.0,
                    help="stochastic depth (timm drop_path_rate); 0 = off")
    ap.add_argument("--task", choices=("multiclass", "binary"), default="multiclass",
                    help="multiclass: cover + one class per method; binary: cover vs. any stego "
                         "(class-weighted loss, cover weight = n_stego/n_cover of train)")
    ap.add_argument("--early-stop-patience", type=int, default=0,
                    help="stop when val AUC has not improved by --early-stop-min-delta for N "
                         "epochs (best.pt is kept, test/export/DONE run as usual); 0 = off")
    ap.add_argument("--early-stop-min-delta", type=float, default=0.002,
                    help="val AUC gain that counts as an improvement for early stopping")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    ap.add_argument("--compile", action="store_true", help="torch.compile (adds a few min of warm-up)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ckpt-minutes", type=float, default=10.0)
    ap.add_argument("--stop-file", type=Path, default=None)
    ap.add_argument("--verify-shards", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke tests)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--shuffle-shards", type=int, default=m6d.SHUFFLE_SHARDS,
                    help="training order: shuffle the samples of this many shards together "
                         "(individually, so a batch almost never holds two versions of one "
                         f"cover; at most {m6d.MAX_SIBLINGS}); memory: this many shards x 2 "
                         "(read-ahead)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="unpack the shards here once (uncompressed .npy) and memory-map them; "
                         "default with more than one process: <data>.unpacked next to --data")
    ap.add_argument("--loader-threads", type=int, default=3,
                    help="batch-gathering threads per process (with --cache-dir / multi-GPU)")
    ap.add_argument("--unpack-jobs", type=int, default=0,
                    help="processes per rank for unpacking (0 = CPUs / world size)")
    ap.add_argument("--sync-every", type=int, default=10,
                    help="multi-GPU: steps between the ranks' stop-file agreement")
    g = ap.add_argument_group("diagnostic (train/m6_diag.py): score checkpoints, no training")
    g.add_argument("--eval-only", action="store_true",
                   help="score --eval-ckpt with BN in eval vs. train mode, grouped vs. shuffled "
                        "batches (no augmentation, --batch-size), write diag-bn.json/.md, exit")
    g.add_argument("--eval-ckpt", default="",
                   help="comma-separated checkpoints: local paths or s3:// URIs")
    g.add_argument("--eval-split", default="train,val", help="comma-separated splits")
    g.add_argument("--eval-samples", type=int, default=20000, help="samples per split")
    g.add_argument("--eval-groups-per-shard", type=int, default=32,
                   help="cover groups taken from each shard of the subset")
    g.add_argument("--eval-out", default="", help="s3:// prefix or directory for the results")
    args = ap.parse_args(argv)
    if args.eval_only and not args.eval_ckpt:
        ap.error("--eval-only needs --eval-ckpt")
    if args.shuffle_shards < 1:
        ap.error("--shuffle-shards must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.eval_only:
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            raise SystemExit("--eval-only runs in a single process (FDT_NPROC=1)")
        from train import m6_diag

        return m6_diag.run(args)
    dd = m6d.Dist()
    try:
        return _main(args, dd)
    finally:
        dd.close()


def _main(args, dd: m6d.Dist) -> int:
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available (driver too old for this torch build?)")
    if dd.enabled and device.type == "cuda":
        device = torch.device("cuda", dd.local_rank)
    dd.init(device)
    say = print if dd.main else (lambda *a, **k: None)
    # only rank 0 talks to S3 (uploads, checkpoint download); the others share its local files
    s3 = S3Run(args.s3_run if dd.main else None)
    world, gbatch = dd.world, args.batch_size * dd.world
    lr_base = args.lr * (gbatch / args.lr_base_batch if args.lr_scale == "linear" else 1.0)
    jargs = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    jargs.update(world_size=world, global_batch=gbatch, lr_effective=lr_base)

    if dd.any(dd.main and s3.get("DONE.json", run / "DONE.json")):
        say("run already finished (DONE.json in S3); nothing to do")
        return 0
    if dd.main:
        (run / "INTERRUPTED").unlink(missing_ok=True)

    index = sh.load_index(args.data)
    classes = index["classes"]  # dataset classes: labels, metrics
    mclasses = model_classes(args.task, classes)  # network outputs, ONNX, model card
    if args.verify_shards:  # each rank checks its share
        t0 = time.time()
        for i, s in enumerate(index["shards"]):
            if i % world == dd.rank and mf.sha256_file(args.data / s["path"]) != s["sha256"]:
                raise SystemExit(f"shard hash mismatch: {s['path']}")
        dd.barrier()
        say(f"verified {len(index['shards'])} shards in {time.time() - t0:.0f}s")
    train_info, val_info, test_info = (sh.shards_of(index, k) for k in ("train", "val", "test"))
    train_paths = [args.data / s["path"] for s in train_info]
    val_paths = [args.data / s["path"] for s in val_info]
    test_paths = [args.data / s["path"] for s in test_info]
    n_train = index["splits"].get("train", 0)
    steps_per_epoch = max(1, n_train // gbatch)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(args.warmup_epochs * steps_per_epoch))

    # multi-GPU (or --cache-dir): unpacked, memory-mapped shards; else the original ShardStream
    indexed = dd.enabled or args.cache_dir is not None
    pin = device.type == "cuda"
    if indexed:
        cache = args.cache_dir or args.data.parent / f"{args.data.name}.unpacked"
        t0 = time.time()
        jobs = args.unpack_jobs or max(1, (os.cpu_count() or 1) // world)
        n_new = m6d.unpack_all(args.data, index["shards"], cache, jobs, dd.rank, world)
        n_new = int(dd.sum(n_new))
        dd.barrier()
        say(f"unpacked {n_new} shards into {cache} in {time.time() - t0:.0f}s "
            f"({len(index['shards']) - n_new} cached)")
        sets = {k: m6d.ShardSet(cache, v) for k, v in
                (("train", train_info), ("val", val_info), ("test", test_info))}

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp]
    if amp_dtype is torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        amp_dtype = torch.float16

    model = build_model(args, len(mclasses)).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_base, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype is torch.float16)
    # balance cover (1 per group) against the stego classes / methods
    cw_list = class_weights(args.task, classes, train_counts(index))
    cw = torch.tensor(cw_list, dtype=torch.float32, device=device)
    settings = effective_settings(args, lr_base, warmup, cw_list)

    state = {"epoch": 0, "shards_done": 0, "step": 0, "best_auc": -1.0, "history": [],
             "es_best": None, "es_bad_epochs": 0, "stopped_early": None}
    ckpt = run / "last.pt"
    if dd.main and not ckpt.exists():
        s3.get("ckpt/last.pt", ckpt)
    if dd.main and ckpt.exists():
        s3.get("best.pt", run / "best.pt")
    dd.barrier()
    if ckpt.exists():
        c = torch.load(ckpt, map_location=device, weights_only=False)
        cargs = c.get("args") or {}
        if cargs.get("task", "multiclass") != args.task:
            raise SystemExit(f"checkpoint was trained with --task {cargs.get('task', 'multiclass')}"
                             f", not {args.task}; use a new --run-dir")
        model.load_state_dict(m6d.strip_module(c["model"]))
        opt.load_state_dict(c["opt"])
        scaler.load_state_dict(c["scaler"])
        state = {"es_best": None, "es_bad_epochs": 0, "stopped_early": None, **c["state"]}
        old_g = state.get("global_batch") or cargs.get("global_batch") or cargs.get(
            "batch_size", args.batch_size)
        if old_g != gbatch:  # other world size / batch: keep the place in the LR schedule
            say(f"global batch {old_g} -> {gbatch}: step {state['step']} -> "
                f"{round(state['step'] * old_g / gbatch)}")
            state["step"] = round(state["step"] * old_g / gbatch)
        say(f"resumed at epoch {state['epoch']} shard {state['shards_done']} step {state['step']}"
            f" (checkpoint world size {cargs.get('world_size', 1)}, now {world})")
    state["global_batch"] = gbatch
    if not indexed:  # ShardStream resumes by shards only
        state.pop("samples_done", None)
    if dd.enabled:  # different augmentation draws per rank (weights are synced by DDP)
        torch.manual_seed(args.seed + 1000 * dd.rank)

    net = model
    if dd.enabled:
        from torch.nn.parallel import DistributedDataParallel as DDP

        net = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
                  gradient_as_bucket_view=True)
    fwd = torch.compile(net) if args.compile else net

    def save(sync: bool = False):  # rank 0 only; the raw model, no "module." prefix
        if not dd.main:
            return
        tmp = run / "last.pt.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "state": state, "args": jargs,
                    "classes": mclasses, "dataset_sha256": index["content_sha256"]}, tmp)
        tmp.replace(ckpt)
        s3.put(ckpt, "ckpt/last.pt", wait=sync)
        s3.put(run / "train_log.jsonl", "train_log.jsonl", wait=sync)

    def run_eval(split: str, paths):
        if indexed:
            return evaluate_dist(model, sets[split], tf, args, classes, amp_dtype, dd, pin)
        return evaluate(model, paths, tf, args, classes, amp_dtype)

    log = open(run / "train_log.jsonl", "a") if dd.main else None

    def emit(rec: dict):
        if log:
            log.write(json.dumps(rec) + "\n")
            log.flush()
        say(json.dumps(rec))

    tf = GpuTransform(device)
    last_ckpt = time.time()
    interrupted = False
    say(f"device={device} amp={amp_dtype} train={n_train} steps/epoch={steps_per_epoch} "
        f"classes={classes} task={args.task} outputs={mclasses} class_weights={cw_list}")
    say(f"regularisation: weight_decay={args.weight_decay:g} dropout={args.dropout:g} "
        f"drop_path={args.drop_path:g} label_smoothing={args.label_smoothing:g} "
        f"early_stop_patience={args.early_stop_patience} "
        f"min_delta={args.early_stop_min_delta:g}")
    say(f"world_size={world} batch/gpu={args.batch_size} global_batch={gbatch} "
        f"lr={lr_base:g} (--lr {args.lr:g}, --lr-scale {args.lr_scale}) warmup_steps={warmup} "
        f"loader={'unpacked+mmap' if indexed else 'npz ShardStream'} "
        f"order=samples shuffled across {args.shuffle_shards} shards "
        f"(<= {m6d.MAX_SIBLINGS} versions of a cover per batch)")

    if state.get("stopped_early"):  # resumed after the early-stop decision: just finish
        say(f"early stop already decided at epoch {state['stopped_early']['epoch']}; finishing")
    while state["epoch"] < args.epochs and not interrupted and not state.get("stopped_early"):
        ep = state["epoch"]
        t_ep, seen, t_log, wait = time.time(), 0, time.time(), 0.0
        if indexed:
            seq = m6d.train_sequence(sets["train"], args.seed, ep, args.shuffle_shards, gbatch)
            done = state.get("samples_done")
            if done is None:  # checkpoint from the ShardStream path
                done = m6d.samples_before_shard(sets["train"], args.seed, ep,
                                                state["shards_done"], args.shuffle_shards)
            stream = m6d.IndexedStream(
                sets["train"], m6d.train_batches(seq, args.batch_size, world, dd.rank,
                                                 done // gbatch),
                args.loader_threads, pin=pin)
        else:
            stream = ShardStream(train_paths, args.batch_size, shuffle=True, seed=args.seed,
                                 epoch=ep, skip_shards=state["shards_done"],
                                 shuffle_shards=args.shuffle_shards)
        it = iter(stream)
        while True:
            t_w = time.perf_counter()
            batch = next(it, None)
            wait += time.perf_counter() - t_w
            if batch is None:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(state["step"], total_steps, warmup, lr_base)
            x, y = tf(batch, augment=True)
            y = train_targets(y, args.task)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = fwd(x)
                loss = F.cross_entropy(logits.float(), y, weight=cw,
                                       label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            state["step"] += 1
            state["shards_done"] = batch["shards_done"]
            if indexed:
                state["samples_done"] = batch["samples_done"]
            seen += len(y)
            if state["step"] % args.log_every == 0:
                dt = time.time() - t_log
                rec = {"t": time.time(), "epoch": ep, "step": state["step"], "loss": loss.item(),
                       "lr": opt.param_groups[0]["lr"], "img_per_s": seen * world / max(dt, 1e-9),
                       "data_wait": round(wait / max(dt, 1e-9), 4)}
                if dd.enabled:
                    rec["data_wait_max"] = round(dd.max(rec["data_wait"]), 4)
                    rec["world_size"] = world
                emit(rec)
                seen, t_log, wait = 0, time.time(), 0.0
            stop = bool(args.stop_file and args.stop_file.exists())
            if dd.enabled:  # all ranks must leave the loop at the same step
                stop = dd.any(stop) if state["step"] % args.sync_every == 0 else False
            if stop:
                say("stop file found (spot interruption?) - checkpointing and exiting")
                save(sync=True)
                interrupted = True
                break
            if dd.main and time.time() - last_ckpt > args.ckpt_minutes * 60:
                save()
                last_ckpt = time.time()
            if args.max_steps and state["step"] >= args.max_steps:
                break
        if interrupted:
            break
        val = run_eval("val", val_paths)
        state["epoch"] += 1
        state["shards_done"] = 0
        if indexed:
            state["samples_done"] = 0
        stop_early = False
        if dd.main:
            score = val.get("auc", float("nan"))
            stop_early = early_stop_update(state, score, args.early_stop_patience,
                                           args.early_stop_min_delta)
            rec = {"t": time.time(), "epoch": ep, "val": val, "epoch_s": time.time() - t_ep}
            if args.early_stop_patience > 0:
                rec["early_stop"] = {"best": state["es_best"],
                                     "bad_epochs": state["es_bad_epochs"],
                                     "patience": args.early_stop_patience}
            state["history"].append(rec)
            emit(rec)
            improved = not math.isnan(score) and score > state["best_auc"]
            if improved or not (run / "best.pt").exists():
                if improved:
                    state["best_auc"] = score
                torch.save({"model": model.state_dict(), "classes": mclasses,
                            "dataset_classes": classes, "args": jargs,
                            "tile": index["tile"], "epoch": ep, "val": val}, run / "best.pt")
                s3.put(run / "best.pt", "best.pt")
        # rank 0 decides (it alone has the metrics); every rank leaves the loop together
        stop_early = dd.any(stop_early) and state["epoch"] < args.epochs  # not after the last
        if stop_early:
            state["stopped_early"] = {"epoch": ep, "epochs_planned": args.epochs,
                                      "best_auc": state["best_auc"],
                                      "bad_epochs": state.get("es_bad_epochs"),
                                      "patience": args.early_stop_patience,
                                      "min_delta": args.early_stop_min_delta}
            say(f"early stop after epoch {ep}: val AUC has not improved by "
                f"{args.early_stop_min_delta:g} for {args.early_stop_patience} epoch(s); "
                f"best {state['best_auc']:.4f}")
            if dd.main:
                emit({"t": time.time(), "early_stop": state["stopped_early"]})
        if dd.main:
            save()
        last_ckpt = time.time()
        if args.max_steps and state["step"] >= args.max_steps:
            break
        if stop_early:
            break

    if log:
        log.close()
    if interrupted:
        if dd.main:
            (run / "INTERRUPTED").write_text(json.dumps({"t": time.time(), "step": state["step"]}))
        s3.flush()
        return EXIT_INTERRUPTED

    # ---- final: test metrics with the best weights, export, upload, DONE marker
    dd.barrier()  # best.pt is written by rank 0
    best = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(m6d.strip_module(best["model"]))
    test = run_eval("test", test_paths)
    if not dd.main:
        return 0
    early = {"enabled": args.early_stop_patience > 0,
             "stopped": bool(state.get("stopped_early")),
             **(state.get("stopped_early") or {"epochs_run": state["epoch"]})}
    metrics = {"dataset": {k: index[k] for k in ("tile", "classes", "families", "licences",
                                                 "ship_ok", "splits", "content_sha256")},
               "task": args.task, "model_classes": mclasses, "settings": settings,
               "early_stop": early,
               "best_epoch": best["epoch"], "val": best["val"], "test": test,
               "history": state["history"], "args": best["args"]}
    (run / "metrics.json").write_text(json.dumps(metrics, indent=1))
    s3.put(run / "metrics.json", "metrics.json")
    print(json.dumps({"test": test}))
    if not args.no_export:
        from export.onnx_export import export_onnx

        card = export_onnx(model.cpu().float().eval(), mclasses, index["tile"],
                           run / "model.onnx",
                           extra={"metrics": {"val": best["val"], "test": test},
                                  "dataset": metrics["dataset"], "model": args.model,
                                  "task": args.task, "training": settings,
                                  "early_stop": early, "best_epoch": best["epoch"]})
        (run / "model_card.json").write_text(json.dumps(card, indent=1))
        s3.put(run / "model.onnx", "model.onnx")
        s3.put(run / "model_card.json", "model_card.json")
    s3.flush()
    (run / "DONE.json").write_text(json.dumps({"finished": time.time(), "test": test,
                                               "best_epoch": best["epoch"],
                                               "early_stop": early}))
    s3.put(run / "DONE.json", "DONE.json", wait=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
