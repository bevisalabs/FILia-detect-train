"""M6 – JPEG steganalysis CNN. GPU stage: pure learning, nothing else.

Input: shards from prep/ (int16 DCT coefficients). On the GPU each batch is dequantised and
inverse-DCT'd without rounding (one batched 8x8 matmul), augmented with the 8 flips/rotations
that keep the JPEG grid, and fed to a timm EfficientNet-B0 (ImageNet-pretrained, 1 input
channel). Classes: cover + one class per stego method; the detection score is
``p_stego = 1 - p(cover)``.

Spot-friendly:
  * a full checkpoint (model, optimiser, scheduler, scaler, position in the epoch) is written
    every ``--ckpt-minutes`` and uploaded to ``--s3-run`` in the background;
  * on start it resumes from the local or S3 checkpoint automatically;
  * if ``--stop-file`` appears (run_train.sh creates it on a Spot interruption notice) it
    checkpoints synchronously and exits with code 3.

At the end: test metrics with the best checkpoint, ONNX export (export/onnx_export.py), upload,
and a ``DONE.json`` marker in S3 so the launcher does not relaunch a finished run.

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
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fdtlib import dct
from fdtlib import manifest as mf
from fdtlib import shards as sh
from fdtlib.metrics import auc, recall_at_fpr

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

    Each batch carries ``shards_done``: how many shards of this epoch were fully emitted before
    it. Resuming skips that many shards (at most one shard is seen twice).
    """

    def __init__(self, paths, batch_size, shuffle, seed, epoch, skip_shards=0, prefetch=8):
        order = list(range(len(paths)))
        if shuffle:
            random.Random(seed * 100_003 + epoch).shuffle(order)
        self.paths = [paths[i] for i in order][skip_shards:]
        self.skip = skip_shards
        self.bs, self.shuffle, self.seed, self.epoch = batch_size, shuffle, seed, epoch
        self.q: queue.Queue = queue.Queue(prefetch)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        buf: dict[str, list] = {"y": [], "qt": [], "label": []}
        nbuf, done = 0, self.skip
        try:
            for k, p in enumerate(self.paths):
                d = sh.read_shard(p)
                n = len(d["label"])
                idx = np.arange(n)
                if self.shuffle:  # shuffle cover groups, keep each cover next to its stego
                    _, start = np.unique(d["cover_id"], return_index=True)
                    bounds = np.sort(start).tolist() + [n]
                    groups = [idx[a:b] for a, b in itertools.pairwise(bounds)]
                    random.Random(hash((self.seed, self.epoch, self.skip + k))).shuffle(groups)
                    idx = np.concatenate(groups)
                for key in buf:
                    buf[key].append(d[key][idx])
                nbuf += n
                while nbuf >= self.bs:
                    batch = {key: np.concatenate(v) for key, v in buf.items()}
                    out = {key: v[: self.bs] for key, v in batch.items()}
                    out["shards_done"] = done
                    self.q.put(out)
                    buf = {key: [v[self.bs :]] for key, v in batch.items()}
                    nbuf -= self.bs
                done = self.skip + k + 1
            if nbuf and not self.shuffle:  # keep the tail for evaluation
                batch = {key: np.concatenate(v) for key, v in buf.items()}
                batch["shards_done"] = done
                self.q.put(batch)
        except Exception as e:
            self.q.put(e)
        self.q.put(None)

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
        label = torch.from_numpy(batch["label"].astype(np.int64)).to(self.device)
        return x.contiguous(memory_format=torch.channels_last), label


# --------------------------------------------------------------------------- metrics
def detection_metrics(p_stego: np.ndarray, labels: np.ndarray, classes: list[str]) -> dict:
    y = (labels > 0).astype(int)
    out = {"n": len(y), "auc": auc(p_stego, y)}
    for fpr in (1e-2, 1e-3):
        if (r := recall_at_fpr(p_stego, y, fpr)) is not None:
            out[f"recall_at_fpr_{fpr:g}"] = r
    # P_E = min over thresholds of (P_FA + P_MD) / 2
    thr = np.unique(p_stego)
    if len(thr) > 2000:
        thr = np.quantile(p_stego, np.linspace(0, 1, 2001))
    pfa = np.array([(p_stego[y == 0] >= t).mean() for t in thr])
    pmd = np.array([(p_stego[y == 1] < t).mean() for t in thr])
    out["p_e"] = float(np.min((pfa + pmd) / 2))
    for i, c in enumerate(classes[1:], 1):
        m = (labels == 0) | (labels == i)
        out[f"auc_{c}"] = auc(p_stego[m], (labels[m] == i).astype(int))
    return out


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


# --------------------------------------------------------------------------- model
def build_model(args, n_classes: int):
    import timm

    model = timm.create_model(args.model, pretrained=args.pretrained, num_classes=n_classes,
                              in_chans=1, drop_rate=args.dropout)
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
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    ap.add_argument("--compile", action="store_true", help="torch.compile (adds a few min of warm-up)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ckpt-minutes", type=float, default=10.0)
    ap.add_argument("--stop-file", type=Path, default=None)
    ap.add_argument("--verify-shards", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke tests)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--no-export", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    s3 = S3Run(args.s3_run)
    jargs = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    if s3.get("DONE.json", run / "DONE.json"):
        print("run already finished (DONE.json in S3); nothing to do")
        return 0

    index = sh.load_index(args.data)
    classes = index["classes"]
    if args.verify_shards:
        t0 = time.time()
        for s in index["shards"]:
            if mf.sha256_file(args.data / s["path"]) != s["sha256"]:
                raise SystemExit(f"shard hash mismatch: {s['path']}")
        print(f"verified {len(index['shards'])} shards in {time.time() - t0:.0f}s")
    train_paths = [args.data / s["path"] for s in sh.shards_of(index, "train")]
    val_paths = [args.data / s["path"] for s in sh.shards_of(index, "val")]
    test_paths = [args.data / s["path"] for s in sh.shards_of(index, "test")]
    n_train = index["splits"].get("train", 0)
    steps_per_epoch = max(1, n_train // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(args.warmup_epochs * steps_per_epoch))

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available (driver too old for this torch build?)")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp]
    if amp_dtype is torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        amp_dtype = torch.float16

    model = build_model(args, len(classes)).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype is torch.float16)
    # balance cover (1 per group) against the stego classes (len(classes)-1 per group)
    cw = torch.ones(len(classes), device=device)
    cw[0] = len(classes) - 1
    fwd = torch.compile(model) if args.compile else model

    state = {"epoch": 0, "shards_done": 0, "step": 0, "best_auc": -1.0, "history": []}
    ckpt = run / "last.pt"
    if not ckpt.exists():
        s3.get("ckpt/last.pt", ckpt)
    if ckpt.exists():
        c = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        scaler.load_state_dict(c["scaler"])
        state = c["state"]
        s3.get("best.pt", run / "best.pt")
        print(f"resumed at epoch {state['epoch']} shard {state['shards_done']} step {state['step']}")

    def save(sync: bool = False):
        tmp = run / "last.pt.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "state": state, "args": jargs,
                    "classes": classes, "dataset_sha256": index["content_sha256"]}, tmp)
        tmp.replace(ckpt)
        s3.put(ckpt, "ckpt/last.pt", wait=sync)
        s3.put(run / "train_log.jsonl", "train_log.jsonl", wait=sync)

    log = open(run / "train_log.jsonl", "a")
    tf = GpuTransform(device)
    last_ckpt = time.time()
    interrupted = False
    print(f"device={device} amp={amp_dtype} train={n_train} steps/epoch={steps_per_epoch} "
          f"classes={classes}")

    while state["epoch"] < args.epochs and not interrupted:
        ep = state["epoch"]
        t_ep, seen, t_log = time.time(), 0, time.time()
        stream = ShardStream(train_paths, args.batch_size, shuffle=True, seed=args.seed,
                             epoch=ep, skip_shards=state["shards_done"])
        for batch in stream:
            for g in opt.param_groups:
                g["lr"] = lr_at(state["step"], total_steps, warmup, args.lr)
            x, y = tf(batch, augment=True)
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
            seen += len(y)
            if state["step"] % args.log_every == 0:
                dt = time.time() - t_log
                rec = {"t": time.time(), "epoch": ep, "step": state["step"], "loss": loss.item(),
                       "lr": opt.param_groups[0]["lr"], "img_per_s": seen / max(dt, 1e-9)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec))
                seen, t_log = 0, time.time()
            if args.stop_file and args.stop_file.exists():
                print("stop file found (spot interruption?) - checkpointing and exiting")
                save(sync=True)
                interrupted = True
                break
            if time.time() - last_ckpt > args.ckpt_minutes * 60:
                save()
                last_ckpt = time.time()
            if args.max_steps and state["step"] >= args.max_steps:
                break
        if interrupted:
            break
        val = evaluate(model, val_paths, tf, args, classes, amp_dtype)
        rec = {"t": time.time(), "epoch": ep, "val": val, "epoch_s": time.time() - t_ep}
        state["history"].append(rec)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec))
        state["epoch"] += 1
        state["shards_done"] = 0
        score = val.get("auc", float("nan"))
        improved = not math.isnan(score) and score > state["best_auc"]
        if improved or not (run / "best.pt").exists():
            if improved:
                state["best_auc"] = score
            torch.save({"model": model.state_dict(), "classes": classes, "args": jargs,
                        "tile": index["tile"], "epoch": ep, "val": val}, run / "best.pt")
            s3.put(run / "best.pt", "best.pt")
        save()
        last_ckpt = time.time()
        if args.max_steps and state["step"] >= args.max_steps:
            break

    log.close()
    if interrupted:
        s3.flush()
        return EXIT_INTERRUPTED

    # ---- final: test metrics with the best weights, export, upload, DONE marker
    best = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    test = evaluate(model, test_paths, tf, args, classes, amp_dtype)
    metrics = {"dataset": {k: index[k] for k in ("tile", "classes", "families", "licences",
                                                 "ship_ok", "splits", "content_sha256")},
               "best_epoch": best["epoch"], "val": best["val"], "test": test,
               "history": state["history"], "args": best["args"]}
    (run / "metrics.json").write_text(json.dumps(metrics, indent=1))
    s3.put(run / "metrics.json", "metrics.json")
    print(json.dumps({"test": test}))
    if not args.no_export:
        from export.onnx_export import export_onnx

        card = export_onnx(model.cpu().float().eval(), classes, index["tile"], run / "model.onnx",
                           extra={"metrics": {"val": best["val"], "test": test},
                                  "dataset": metrics["dataset"], "model": args.model})
        (run / "model_card.json").write_text(json.dumps(card, indent=1))
        s3.put(run / "model.onnx", "model.onnx")
        s3.put(run / "model_card.json", "model_card.json")
    s3.flush()
    (run / "DONE.json").write_text(json.dumps({"finished": time.time(), "test": test}))
    s3.put(run / "DONE.json", "DONE.json", wait=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
