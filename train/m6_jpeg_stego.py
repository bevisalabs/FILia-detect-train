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

Long runs (docs/AWS-TRAINING.md, "Long-run options"): ``--select-metric`` (checkpoint choice and
early stop on AUC or TPR at 1e-2 / 1e-3 FPR), ``--ema-decay`` (EMA of weights and BN buffers, used
for validation, best.pt and export), ``--bn-recalib-batches`` (PreciseBN before test/export),
``--payload-head`` (second output: payload estimate in bpnzAC). Always on: the sibling guard
(``--sibling-guard``, from the sampler) and the per-epoch BN train/eval gap check
(``--bn-gap-samples``).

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
import itertools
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
    Training batches also carry ``siblings`` (:func:`train.m6_dist.sibling_stats` of the batch:
    most versions of one cover, sibling pairs, samples sharing their cover), the input of the
    trainer's sibling guard. :meth:`close` stops the reader early (only part of it consumed).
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
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    class _Stopped(Exception):
        pass

    def _put(self, item):
        while True:
            if self._stop.is_set():
                raise self._Stopped
            try:
                self.q.put(item, timeout=0.5)
                return
            except queue.Full:
                continue

    def close(self):
        """Stop the reader thread and drop what it has queued (frees the shard windows)."""
        self._stop.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def _run(self):
        try:
            if self.shuffle:
                self._run_mixed()
            else:
                self._run_plain()
            self._put(None)
        except self._Stopped:
            return
        except Exception as e:
            try:
                self._put(e)
                self._put(None)
            except self._Stopped:
                return

    def _run_plain(self):
        buf: dict[str, list] = {"y": [], "qt": [], "label": [], "payload": []}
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
                self._put(out)
                buf = {key: [v[self.bs :]] for key, v in batch.items()}
                nbuf -= self.bs
            done = self.skip + k + 1
        if nbuf:  # keep the tail for evaluation
            batch = {key: np.concatenate(v) for key, v in buf.items()}
            batch["shards_done"] = done
            self._put(batch)

    def _run_mixed(self):
        keys = ("y", "qt", "label", "payload", "cover_id")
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
                        self._put(self._emit(carry, done))
                        carry = None
                while carry is None and pos + self.bs <= n:
                    self._put(self._emit(take(pos, pos + self.bs), done))
                    pos += self.bs
                if carry is None and pos < n:
                    carry = take(pos, n)
                del parts, take

    @staticmethod
    def _emit(b: dict, done: int) -> dict:
        b = dict(b)
        b["siblings"] = m6d.sibling_stats(b.pop("cover_id"))
        b["shards_done"] = done
        return b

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

    def payload(self, batch) -> torch.Tensor:
        """True payload (bpnzAC, 0 for covers) of a batch, float32 on the device."""
        pl = batch["payload"]
        if not isinstance(pl, torch.Tensor):
            pl = torch.from_numpy(np.asarray(pl, np.float32))
        return pl.to(self.device, non_blocking=True).float()


# --------------------------------------------------------------------------- metrics
def split_out(out):
    """(logits, payload prediction or None): the network returns a tuple with --payload-head."""
    if isinstance(out, tuple):
        return out[0], out[1]
    return out, None


@torch.no_grad()
def _score(model, stream, tf, amp_dtype):
    """p_stego, labels, payload predictions (bpnzAC) and true payloads of every batch."""
    was = model.training
    model.eval()
    ps, ls, pp, pt = [], [], [], []
    for batch in stream:
        x, y = tf(batch, augment=False)
        with torch.autocast(tf.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, pl = split_out(model(x))
        prob = logits.float().softmax(1)
        ps.append((1 - prob[:, 0]).cpu().numpy())
        ls.append(y.cpu().numpy())
        if pl is not None:
            pp.append(payload_bpnzac(pl).cpu().numpy())
            pt.append(np.asarray(batch["payload"], np.float32))
    model.train(was)

    def cat(v, dt):
        return np.concatenate(v) if v else np.zeros(0, dt)

    return (cat(ps, np.float32), cat(ls, np.int64), cat(pp, np.float32) if pp else None,
            cat(pt, np.float32) if pt else None)


def _metrics(p, lab, pp, pt, classes, bins):
    if len(p) == 0:
        return {"n": 0}
    out = detection_metrics(p, lab, classes)
    if pp is not None and len(pp):
        out["payload"] = payload_metrics(pp, pt, lab, classes, bins)
    return out


def evaluate(model, paths, tf, args, classes, amp_dtype):
    stream = ShardStream(paths, args.batch_size * 2, shuffle=False, seed=0, epoch=0)
    p, lab, pp, pt = _score(model, stream, tf, amp_dtype)
    return _metrics(p, lab, pp, pt, classes, payload_bins(args))


def evaluate_dist(model, ss, tf, args, classes, amp_dtype, dd, pin=False):
    """Like :func:`evaluate`, on the unpacked shards: every rank scores a contiguous share, the
    predictions are gathered in rank order (= natural order) and rank 0 computes the metrics.
    Other ranks return ``{}``."""
    batches = m6d.eval_batches(ss, args.batch_size * 2, dd.world, dd.rank)
    stream = m6d.IndexedStream(ss, batches, args.loader_threads, pin=pin)
    p, lab, pp, pt = _score(model, stream, tf, amp_dtype)
    p, lab = dd.gather_cat(p), dd.gather_cat(lab)
    if hasattr(model, "payload_head"):  # every rank takes part in the gather, even if empty
        z = np.zeros(0, np.float32)
        pp = dd.gather_cat(pp if pp is not None else z)
        pt = dd.gather_cat(pt if pt is not None else z)
    if not dd.main:
        return {}
    return _metrics(p, lab, pp, pt, classes, payload_bins(args))


# --------------------------------------------------------------------------- payload head
PAYLOAD_SCALE = 0.1  # the head predicts payload / PAYLOAD_SCALE (targets ~0..5, Huber loss)
PAYLOAD_BIN_NAMES = ("small", "medium", "large")


class PayloadNet(torch.nn.Module):
    """The timm classifier plus a payload-regression head on the same pooled features.

    ``forward`` returns ``(logits, payload / PAYLOAD_SCALE)``; :func:`payload_bpnzac` turns the
    second output into bpnzAC. The head sees the pooled features after the classifier's dropout.
    State-dict keys: ``net.*`` (the timm model) and ``payload_head.*``.
    """

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net
        self.payload_head = torch.nn.Linear(net.num_features, 1)
        torch.nn.init.zeros_(self.payload_head.weight)
        torch.nn.init.zeros_(self.payload_head.bias)

    def forward(self, x):
        f = self.net.forward_head(self.net.forward_features(x), pre_logits=True)
        return self.net.get_classifier()(f), self.payload_head(f).squeeze(-1)


def payload_bpnzac(pred: torch.Tensor) -> torch.Tensor:
    """Payload head output -> bpnzAC (>= 0), float32."""
    return (pred.float() * PAYLOAD_SCALE).clamp_min(0.0)


def payload_loss(pred: torch.Tensor, payload: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(pred.float(), payload / PAYLOAD_SCALE, beta=1.0)


def payload_bins(args) -> list[float]:
    return [float(v) for v in str(getattr(args, "payload_bins", "0.15,0.3")).split(",") if v]


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a, kind="mergesort"), kind="mergesort").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="mergesort"), kind="mergesort").astype(np.float64)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def payload_metrics(pred, true, labels, classes, bins) -> dict:
    """Payload estimate quality: MAE (bpnzAC) overall, on covers, on stego, per method and per
    true-payload bin of the stego samples; Spearman rank correlation of estimate and truth on
    stego (overall and per method: how well it ranks payload size); share of stego samples whose
    estimate lands in the right bin, and the bin confusion (rows = true bin, columns = estimated
    bin)."""
    pred, true, labels = (np.asarray(pred, np.float64), np.asarray(true, np.float64),
                          np.asarray(labels))
    err = np.abs(pred - true)
    st = labels > 0
    names = (list(PAYLOAD_BIN_NAMES) if len(bins) == 2
             else [f"bin{i}" for i in range(len(bins) + 1)])
    tb, pb = np.digitize(true, bins), np.digitize(pred, bins)
    out = {"n": int(len(pred)), "mae": float(err.mean()),
           "mae_cover": float(err[~st].mean()) if (~st).any() else None,
           "mean_cover_estimate": float(pred[~st].mean()) if (~st).any() else None,
           "mae_stego": float(err[st].mean()) if st.any() else None,
           "spearman_stego": _spearman(pred[st], true[st]),
           "bins": {"edges": [float(e) for e in bins], "names": names},
           "bin_accuracy_stego": float((tb[st] == pb[st]).mean()) if st.any() else None}
    for i, c in enumerate(classes[1:], 1):
        m = labels == i
        if m.any():
            out[f"mae_{c}"] = float(err[m].mean())
            out[f"spearman_{c}"] = _spearman(pred[m], true[m])
    conf = np.zeros((len(names), len(names)), np.int64)
    for k, nm in enumerate(names):
        m = st & (tb == k)
        out[f"mae_bin_{nm}"] = float(err[m].mean()) if m.any() else None
        out[f"n_bin_{nm}"] = int(m.sum())
        if m.any():
            conf[k] = np.bincount(pb[m], minlength=len(names))[:len(names)]
    out["bin_confusion_stego"] = conf.tolist()
    return out


# --------------------------------------------------------------------------- selection / EMA / BN
SELECT_KEYS = {"auc": "auc", "tpr_at_fpr_0.01": "recall_at_fpr_0.01",
               "tpr_at_fpr_0.001": "recall_at_fpr_0.001"}


def select_score(val: dict, metric: str) -> float:
    """The checkpoint-selection / early-stop score of a val result (NaN if not measurable)."""
    v = val.get(SELECT_KEYS[metric])
    return float("nan") if v is None else float(v)


def check_select_metric(index: dict, metric: str) -> None:
    """A TPR-at-FPR metric needs at least 1/FPR val covers; fail before training otherwise."""
    if metric == "auc":
        return
    fpr = float(metric.rsplit("_", 1)[1])
    cover = index["classes"][0]
    n = sum(int((s.get("counts") or {}).get(cover, 0)) for s in sh.shards_of(index, "val"))
    if n < round(1 / fpr):
        raise SystemExit(f"--select-metric {metric} needs >= {round(1 / fpr)} val covers, the "
                         f"dataset has {n}; use --select-metric auc")


class WeightEMA:
    """Exponential moving average of the weights *and* the floating-point buffers (BatchNorm
    running mean/var), like timm's ModelEmaV3; integer buffers (num_batches_tracked) are copied.

    The decay ramps up as ``min(decay, (1 + step) / (10 + step))`` so the average is not
    dominated by the initial (pretrained) weights early on. Updated after every optimiser step;
    the copy lives on the training device, in eval mode, without gradients. Every DDP rank keeps
    an identical copy (weights and BN buffers are identical across ranks).
    """

    def __init__(self, model: torch.nn.Module, decay: float):
        import copy

        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        src, dst = model.state_dict(), self.module.state_dict()
        self._f = [(dst[k], src[k]) for k in dst if dst[k].dtype.is_floating_point]
        self._i = [(dst[k], src[k]) for k in dst if not dst[k].dtype.is_floating_point]

    def decay_at(self, step: int) -> float:
        return min(self.decay, (1 + step) / (10 + step))

    @torch.no_grad()
    def update(self, step: int) -> None:
        w = 1.0 - self.decay_at(step)
        if self._f:
            torch._foreach_lerp_([d for d, _ in self._f], [s for _, s in self._f], w)
        for d, s in self._i:
            d.copy_(s)

    def state_dict(self) -> dict:
        return self.module.state_dict()

    def load_state_dict(self, sd: dict) -> None:
        self.module.load_state_dict(sd)


def _bn_layers(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]


@torch.no_grad()
def bn_recalibrate(model, stream, n_batches: int, tf, amp_dtype, dd=None) -> int:
    """PreciseBN: recompute the BatchNorm running statistics as the plain average over
    ``n_batches`` batches (``momentum=None``), BN layers in train mode, everything else in eval
    mode (dropout / drop path off), no augmentation, no weight update. Under DDP the per-rank
    statistics are averaged (mean; variance via E[x²]). Returns the batches used."""
    bns = _bn_layers(model)
    if not bns or n_batches <= 0:
        return 0
    model.eval()
    moms = []
    for m in bns:
        moms.append(m.momentum)
        m.reset_running_stats()
        m.momentum = None
        m.train()
    k = 0
    try:
        for batch in stream:
            x, _ = tf(batch, augment=False)
            with torch.autocast(tf.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                model(x)
            k += 1
            if k >= n_batches:
                break
    finally:
        for m, mom in zip(bns, moms, strict=True):
            m.momentum = mom
        model.eval()
    if dd is not None and dd.enabled:
        for m in bns:
            ex2 = m.running_var + m.running_mean ** 2
            dd.mean_(m.running_mean)
            dd.mean_(ex2)
            m.running_var.copy_(ex2 - m.running_mean ** 2)
    return k


def bn_gap_subset(val_paths, n: int, batch: int, seed: int, total: int):
    """A fixed val subset of whole cover groups in grouped order (each cover next to its stego
    versions), for the per-epoch train-vs-eval BatchNorm gap check."""
    from train import m6_diag

    return m6_diag.pick_subset(val_paths, n, batch, 32, seed, total=total)


def bn_gap_check(model, subset, batch: int, tf, amp_dtype) -> dict:
    """AUC on grouped batches with BN batch statistics (train mode: what the sibling shortcut
    would exploit) minus AUC in eval mode, on the fixed val subset. Weights and running
    statistics are not changed."""
    from train import m6_diag

    data, order = subset
    if len(order) == 0:
        return {"n": 0}
    was = model.training
    res = {"n": int(len(order))}
    try:
        for key, bn in (("auc_eval", False), ("auc_bntrain_grouped", True)):
            p, _ = m6_diag.score(model, data, order, batch, tf, amp_dtype, bn)
            res[key] = detection_metrics(p, data["label"], ["cover", "stego"])["auc"]
    finally:
        model.train(was)
    res["gap"] = res["auc_bntrain_grouped"] - res["auc_eval"]
    return res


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
                             "max_siblings_per_batch": m6d.MAX_SIBLINGS,
                             "sibling_guard": getattr(args, "sibling_guard", None)},
            "select_metric": getattr(args, "select_metric", "auc"),
            "ema_decay": getattr(args, "ema_decay", 0.0),
            "bn_recalib_batches": getattr(args, "bn_recalib_batches", 0),
            "bn_gap_samples": getattr(args, "bn_gap_samples", 0),
            "payload_head": bool(getattr(args, "payload_head", False)),
            "payload_loss_weight": getattr(args, "payload_loss_weight", None),
            "payload_bins": payload_bins(args) if getattr(args, "payload_head", False) else None}


# --------------------------------------------------------------------------- model
def build_model(args, n_classes: int):
    import timm

    model = timm.create_model(args.model, pretrained=args.pretrained, num_classes=n_classes,
                              in_chans=1, drop_rate=args.dropout,
                              drop_path_rate=getattr(args, "drop_path", 0.0) or 0.0)
    if args.stem_stride == 1 and hasattr(model, "conv_stem"):
        model.conv_stem.stride = (1, 1)  # ALASKA2 trick: keep high-frequency detail, ~4x FLOPs
    if getattr(args, "payload_head", False):
        model = PayloadNet(model)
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
                    help="stop when the val --select-metric has not improved by "
                         "--early-stop-min-delta for N epochs (best.pt is kept, test/export/DONE "
                         "run as usual); 0 = off")
    ap.add_argument("--early-stop-min-delta", type=float, default=0.002,
                    help="val --select-metric gain that counts as an improvement for early "
                         "stopping")
    ap.add_argument("--select-metric", choices=tuple(SELECT_KEYS), default="auc",
                    help="val metric (eval mode) that picks best.pt and drives early stopping: "
                         "auc, or the TPR (recall) at 1e-2 / 1e-3 FPR (needs >= 1/FPR val covers)")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="keep an EMA of the weights and BN buffers (e.g. 0.999); validation, "
                         "best.pt, test and export then use the EMA weights; 0 = off")
    ap.add_argument("--bn-recalib-batches", type=int, default=0,
                    help="before the final test/export: recompute the BN statistics over N "
                         "individually shuffled training batches (PreciseBN; kept only if val "
                         "--select-metric does not drop); 0 = off")
    ap.add_argument("--bn-gap-samples", type=int, default=1024,
                    help="per epoch: AUC with BN batch statistics on grouped batches minus eval-mode "
                         "AUC on this many val samples (sibling-shortcut guard); 0 = off")
    ap.add_argument("--bn-gap-warn", type=float, default=0.05,
                    help="warn when the BN train/eval gap exceeds this")
    ap.add_argument("--sibling-guard", type=int, default=m6d.MAX_SIBLINGS,
                    help="fail if a training batch holds more versions of one cover than this")
    ap.add_argument("--payload-head", action="store_true",
                    help="second output: estimated payload (bpnzAC; covers 0), Huber loss on the "
                         "shards' payload, shared backbone; ONNX output payload_bpnzac")
    ap.add_argument("--payload-loss-weight", type=float, default=0.2,
                    help="weight of the payload loss relative to the classification loss")
    ap.add_argument("--payload-bins", default="0.15,0.3",
                    help="bpnzAC edges of the payload bins small / medium / large (reports, card)")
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
    if not 0.0 <= args.ema_decay < 1.0:
        ap.error("--ema-decay must be in [0, 1)")
    if args.bn_recalib_batches < 0 or args.bn_gap_samples < 0:
        ap.error("--bn-recalib-batches and --bn-gap-samples must be >= 0")
    if args.sibling_guard < 1:
        ap.error("--sibling-guard must be >= 1")
    try:
        bins = payload_bins(args)
    except ValueError:
        ap.error("--payload-bins: comma-separated numbers")
    if bins != sorted(bins) or not bins:
        ap.error("--payload-bins: increasing edges")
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
    check_select_metric(index, args.select_metric)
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
    metric = args.select_metric

    state = {"epoch": 0, "shards_done": 0, "step": 0, "best_auc": -1.0, "best_score": None,
             "select_metric": metric, "history": [],
             "es_best": None, "es_bad_epochs": 0, "stopped_early": None}
    ckpt = run / "last.pt"
    if dd.main and not ckpt.exists():
        s3.get("ckpt/last.pt", ckpt)
    if dd.main and ckpt.exists():
        s3.get("best.pt", run / "best.pt")
    dd.barrier()
    c = None
    if ckpt.exists():
        c = torch.load(ckpt, map_location=device, weights_only=False)
        cargs = c.get("args") or {}
        if cargs.get("task", "multiclass") != args.task:
            raise SystemExit(f"checkpoint was trained with --task {cargs.get('task', 'multiclass')}"
                             f", not {args.task}; use a new --run-dir")
        if bool(cargs.get("payload_head", False)) != bool(args.payload_head):
            raise SystemExit("checkpoint and --payload-head disagree; use a new --run-dir")
        model.load_state_dict(m6d.strip_module(c["model"]))
        opt.load_state_dict(c["opt"])
        scaler.load_state_dict(c["scaler"])
        state = {"es_best": None, "es_bad_epochs": 0, "stopped_early": None, **c["state"]}
        if state.get("best_score") is None and state.get("best_auc", -1.0) >= 0 \
                and state.get("select_metric", "auc") == "auc":
            state["best_score"] = state["best_auc"]  # checkpoint from before --select-metric
        if state.get("select_metric", "auc") != metric:
            raise SystemExit(f"checkpoint selects on {state.get('select_metric', 'auc')}, not "
                             f"--select-metric {metric}; use a new --run-dir")
        old_g = state.get("global_batch") or cargs.get("global_batch") or cargs.get(
            "batch_size", args.batch_size)
        if old_g != gbatch:  # other world size / batch: keep the place in the LR schedule
            say(f"global batch {old_g} -> {gbatch}: step {state['step']} -> "
                f"{round(state['step'] * old_g / gbatch)}")
            state["step"] = round(state["step"] * old_g / gbatch)
        say(f"resumed at epoch {state['epoch']} shard {state['shards_done']} step {state['step']}"
            f" (checkpoint world size {cargs.get('world_size', 1)}, now {world})")
    state["global_batch"] = gbatch
    state["select_metric"] = metric
    if not indexed:  # ShardStream resumes by shards only
        state.pop("samples_done", None)
    ema = WeightEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    if ema is not None and c is not None:
        if c.get("ema") is not None:
            ema.load_state_dict(m6d.strip_module(c["ema"]))
        else:
            say("checkpoint has no EMA weights: the EMA starts from the current weights")
    del c
    emodel = ema.module if ema is not None else model  # validated, best.pt, test, export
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
                    "ema": ema.state_dict() if ema is not None else None,
                    "classes": mclasses, "dataset_sha256": index["content_sha256"]}, tmp)
        tmp.replace(ckpt)
        s3.put(ckpt, "ckpt/last.pt", wait=sync)
        s3.put(run / "train_log.jsonl", "train_log.jsonl", wait=sync)

    def run_eval(split: str, paths, m=None):
        m = emodel if m is None else m
        if indexed:
            return evaluate_dist(m, sets[split], tf, args, classes, amp_dtype, dd, pin)
        return evaluate(m, paths, tf, args, classes, amp_dtype)

    log = open(run / "train_log.jsonl", "a") if dd.main else None

    def emit(rec: dict):
        if log:
            log.write(json.dumps(rec) + "\n")
            log.flush()
        say(json.dumps(rec))

    tf = GpuTransform(device)
    last_ckpt = time.time()
    interrupted = False
    gap_subset = None
    if dd.main and args.bn_gap_samples > 0:
        gap_subset = bn_gap_subset(val_paths, args.bn_gap_samples, args.batch_size, args.seed,
                                   int(index["splits"].get("val", 0)))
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
    say(f"select_metric={metric} ema_decay={args.ema_decay:g} "
        f"bn_recalib_batches={args.bn_recalib_batches} "
        f"bn_gap_samples={len(gap_subset[1]) if gap_subset else 0} "
        f"sibling_guard={args.sibling_guard} payload_head={args.payload_head}"
        + (f" (loss weight {args.payload_loss_weight:g}, bins {payload_bins(args)})"
           if args.payload_head else ""))

    if state.get("stopped_early"):  # resumed after the early-stop decision: just finish
        say(f"early stop already decided at epoch {state['stopped_early']['epoch']}; finishing")
    while state["epoch"] < args.epochs and not interrupted and not state.get("stopped_early"):
        ep = state["epoch"]
        t_ep, seen, t_log, wait = time.time(), 0, time.time(), 0.0
        sib_max, sib_pairs, sib_shared, sib_n = 0, 0, 0, 0
        pl_loss_sum, pl_loss_n = 0.0, 0
        sib_table = None
        if indexed:
            seq = m6d.train_sequence(sets["train"], args.seed, ep, args.shuffle_shards, gbatch)
            sib_table = m6d.batch_siblings(sets["train"], seq, gbatch)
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
            # sibling guard: versions of one cover in this (global) batch, from the sampler
            sib = (tuple(int(v) for v in sib_table[batch["samples_done"] // gbatch - 1])
                   if sib_table is not None else batch.get("siblings"))
            if sib is not None:
                sib_max = max(sib_max, sib[0])
                sib_pairs += sib[1]
                sib_shared += sib[2]
                sib_n += 1
                if sib[0] > args.sibling_guard:
                    raise SystemExit(
                        f"SIBLING GUARD: a training batch holds {sib[0]} versions of one cover "
                        f"(limit --sibling-guard {args.sibling_guard}) at epoch {ep} step "
                        f"{state['step']}: the sample order is broken (BatchNorm shortcut, see "
                        "docs/AWS-TRAINING.md); refusing to train")
            for g in opt.param_groups:
                g["lr"] = lr_at(state["step"], total_steps, warmup, lr_base)
            x, y = tf(batch, augment=True)
            y = train_targets(y, args.task)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits, pl = split_out(fwd(x))
                loss = F.cross_entropy(logits.float(), y, weight=cw,
                                       label_smoothing=args.label_smoothing)
                if pl is not None:
                    lp = payload_loss(pl, tf.payload(batch))
                    loss = loss + args.payload_loss_weight * lp
                    pl_loss_sum = pl_loss_sum + lp.detach()  # no sync per step
                    pl_loss_n += 1
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(state["step"])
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
                if pl is not None:
                    rec["loss_payload"] = lp.item()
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
        if not indexed:
            stream.close()
        if interrupted:
            break
        val = run_eval("val", val_paths)
        gap = None
        if dd.main and gap_subset is not None:
            gap = bn_gap_check(model, gap_subset, args.batch_size, tf, amp_dtype)
        net.train()
        state["epoch"] += 1
        state["shards_done"] = 0
        if indexed:
            state["samples_done"] = 0
        stop_early = False
        if dd.main:
            score = select_score(val, metric)
            stop_early = early_stop_update(state, score, args.early_stop_patience,
                                           args.early_stop_min_delta)
            rec = {"t": time.time(), "epoch": ep, "val": val, "epoch_s": time.time() - t_ep,
                   "select": {"metric": metric, "score": score},
                   "ema": ema is not None,
                   "siblings": {"batches": sib_n, "max": sib_max,
                                "pairs_mean": sib_pairs / max(1, sib_n),
                                "shared_mean": sib_shared / max(1, sib_n)}}
            if pl_loss_n:
                rec["train_loss_payload_mean"] = float(pl_loss_sum) / pl_loss_n
            if gap is not None:
                rec["bn_gap"] = gap
                if gap.get("gap") is not None and gap["gap"] > args.bn_gap_warn:
                    say(f"WARNING: BN train/eval gap {gap['gap']:.3f} > {args.bn_gap_warn:g} "
                        "on grouped val batches: the network may use its batch siblings")
            if args.early_stop_patience > 0:
                rec["early_stop"] = {"best": state["es_best"],
                                     "bad_epochs": state["es_bad_epochs"],
                                     "patience": args.early_stop_patience}
            improved = not math.isnan(score) and (state.get("best_score") is None
                                                  or score > state["best_score"])
            if improved:
                state["best_score"] = score
                if metric == "auc":
                    state["best_auc"] = score
            rec["select"]["best"] = state.get("best_score")
            rec["select"]["improved"] = improved
            state["history"].append(rec)
            emit(rec)
            if improved or not (run / "best.pt").exists():
                torch.save({"model": emodel.state_dict(), "classes": mclasses,
                            "dataset_classes": classes, "args": jargs, "ema": ema is not None,
                            "tile": index["tile"], "epoch": ep, "val": val,
                            "select": {"metric": metric, "score": score}}, run / "best.pt")
                s3.put(run / "best.pt", "best.pt")
        # rank 0 decides (it alone has the metrics); every rank leaves the loop together
        stop_early = dd.any(stop_early) and state["epoch"] < args.epochs  # not after the last
        if stop_early:
            state["stopped_early"] = {"epoch": ep, "epochs_planned": args.epochs,
                                      "select_metric": metric,
                                      "best_score": state.get("best_score"),
                                      "bad_epochs": state.get("es_bad_epochs"),
                                      "patience": args.early_stop_patience,
                                      "min_delta": args.early_stop_min_delta}
            best_s = state.get("best_score")
            say(f"early stop after epoch {ep}: val {metric} has not improved by "
                f"{args.early_stop_min_delta:g} for {args.early_stop_patience} epoch(s); "
                f"best {best_s if best_s is None else round(best_s, 4)}")
            if dd.main:
                emit({"t": time.time(), "early_stop": state["stopped_early"]})
        if dd.main:
            save()
        last_ckpt = time.time()
        if args.max_steps and state["step"] >= args.max_steps:
            break
        if stop_early:
            break

    if interrupted:
        if log:
            log.close()
        if dd.main:
            (run / "INTERRUPTED").write_text(json.dumps({"t": time.time(), "step": state["step"]}))
        s3.flush()
        return EXIT_INTERRUPTED

    # ---- final: best weights (EMA if on), BN recalibration, test metrics, export, DONE marker
    dd.barrier()  # best.pt is written by rank 0
    best = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(m6d.strip_module(best["model"]))
    model.eval()
    val_final = best["val"]
    recal = {"batches_requested": args.bn_recalib_batches}
    if args.bn_recalib_batches > 0:
        t0 = time.time()
        saved_bn = {k: v.clone() for k, v in model.state_dict().items()
                    if "running_" in k or "num_batches_tracked" in k}
        # a fresh, individually shuffled order (epoch index args.epochs is never trained)
        if indexed:
            rseq = m6d.train_sequence(sets["train"], args.seed, args.epochs, args.shuffle_shards,
                                      gbatch)
            rb = list(itertools.islice(m6d.train_batches(rseq, args.batch_size, world, dd.rank),
                                       args.bn_recalib_batches))
            rstream = m6d.IndexedStream(sets["train"], rb, args.loader_threads, pin=pin)
        else:
            rstream = ShardStream(train_paths, args.batch_size, shuffle=True, seed=args.seed,
                                  epoch=args.epochs, shuffle_shards=args.shuffle_shards)
        used = bn_recalibrate(model, rstream, args.bn_recalib_batches, tf, amp_dtype, dd)
        if not indexed:
            rstream.close()
        val_after = run_eval("val", val_paths, model)
        before = select_score(best["val"], metric)
        after = select_score(val_after, metric) if dd.main else float("nan")
        keep = dd.main and not (after < before)  # NaN after -> not < -> keep only if both NaN
        keep = dd.any(keep)
        if keep:
            val_final = val_after
        else:
            model.load_state_dict({**model.state_dict(), **saved_bn})
        recal.update({"batches_used": used, "seconds": round(time.time() - t0, 1),
                      "select_metric": metric, "before": before, "after": after, "kept": keep,
                      "val_after": val_after if dd.main else None})
        say(f"BN recalibration over {used} batches: val {metric} {before:.4f} -> {after:.4f} "
            f"({'kept' if keep else 'reverted'})")
    test = run_eval("test", test_paths, model)
    if log:
        if args.bn_recalib_batches > 0:
            emit({"t": time.time(), "bn_recalib": recal})
        log.close()
    if not dd.main:
        return 0
    early = {"enabled": args.early_stop_patience > 0,
             "stopped": bool(state.get("stopped_early")),
             **(state.get("stopped_early") or {"epochs_run": state["epoch"]})}
    selection = {"metric": metric, "best_epoch": best["epoch"],
                 "score": select_score(best["val"], metric), "ema": bool(best.get("ema")),
                 "why": f"highest val {metric} (eval mode"
                        + (", EMA weights" if best.get("ema") else "") + ") over the epochs run"}
    metrics = {"dataset": {k: index[k] for k in ("tile", "classes", "families", "licences",
                                                 "ship_ok", "splits", "content_sha256")},
               "task": args.task, "model_classes": mclasses, "settings": settings,
               "early_stop": early, "selection": selection, "bn_recalib": recal,
               "best_epoch": best["epoch"], "val": val_final, "val_at_selection": best["val"],
               "test": test, "history": state["history"], "args": best["args"]}
    (run / "metrics.json").write_text(json.dumps(metrics, indent=1))
    s3.put(run / "metrics.json", "metrics.json")
    print(json.dumps({"test": test}))
    if not args.no_export:
        from export.onnx_export import export_onnx

        extra = {"metrics": {"val": val_final, "test": test}, "dataset": metrics["dataset"],
                 "model": args.model, "task": args.task, "training": settings,
                 "early_stop": early, "best_epoch": best["epoch"], "selection": selection,
                 "bn_recalib": {k: v for k, v in recal.items() if k != "val_after"}}
        if args.payload_head:
            extra["payload"] = payload_card(val_final.get("payload"), test.get("payload"),
                                            payload_bins(args))
        card = export_onnx(model.cpu().float().eval(), mclasses, index["tile"],
                           run / "model.onnx", extra=extra)
        (run / "model_card.json").write_text(json.dumps(card, indent=1))
        s3.put(run / "model.onnx", "model.onnx")
        s3.put(run / "model_card.json", "model_card.json")
    s3.flush()
    (run / "DONE.json").write_text(json.dumps({"finished": time.time(), "test": test,
                                               "best_epoch": best["epoch"],
                                               "selection": selection,
                                               "early_stop": early}))
    s3.put(run / "DONE.json", "DONE.json", wait=True)
    return 0


def payload_card(val: dict | None, test: dict | None, bins: list[float]) -> dict:
    """Model-card section for the payload output: bins and their quality, not raw numbers."""
    keep = ("mae_stego", "spearman_stego", "bin_accuracy_stego", "bin_confusion_stego",
            "mean_cover_estimate")
    names = list(PAYLOAD_BIN_NAMES) if len(bins) == 2 else [f"bin{i}" for i in range(len(bins) + 1)]

    def pick(m):
        if not m:
            return None
        return {k: m.get(k) for k in keep} | {f"mae_bin_{n}": m.get(f"mae_bin_{n}") for n in names}

    return {"output": "payload_bpnzac", "unit": "bits per non-zero AC DCT coefficient (bpnzAC)",
            "bins": {"edges": bins, "names": names},
            "note": "Rough estimate of the embedded payload. Unreliable at small payloads and "
                    "meaningless when p_stego is low; report the bin (small / medium / large), "
                    "not the number.",
            "val": pick(val), "test": pick(test)}


if __name__ == "__main__":
    raise SystemExit(main())
