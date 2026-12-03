"""Fine-tune a 3D CNN on incident videos.

    python -m vad.train --data data/UCF-Crime --epochs 15 --arch r3d_18 --out runs/r3d18

Writes `best.pt` (by validation macro-F1), `splits/*.csv`, and `metrics.json`
with test-set accuracy, macro-F1, per-class scores and the confusion matrix.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import Sample, class_weights, index_folder, read_split, stratified_split, write_split
from .labels import CLASSES
from .metrics import report
from .model import build_model, count_parameters, to_tensor
from .video import sample_clip


class ClipDataset(Dataset):
    def __init__(self, samples: list[Sample], num_frames: int = 16, size: int = 112, train: bool = False):
        self.samples, self.num_frames, self.size, self.train = samples, num_frames, size, train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        rng = np.random.default_rng() if self.train else None
        clip = sample_clip(s.path, self.num_frames, self.size, train=self.train, rng=rng)
        if self.train and np.random.rand() < 0.5:
            clip = clip[:, :, ::-1].copy()  # horizontal flip
        return to_tensor(clip), s.label_idx


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        y_pred += logits.argmax(1).cpu().tolist()
        y_true += y.tolist()
    return report(y_true, y_pred, CLASSES)


def train(args) -> dict:
    torch.manual_seed(args.seed)
    out = Path(args.out)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    if args.splits:
        tr, va, te = (read_split(Path(args.splits) / f"{n}.csv") for n in ("train", "val", "test"))
    else:
        tr, va, te = stratified_split(index_folder(args.data), seed=args.seed)
    for name, part in (("train", tr), ("val", va), ("test", te)):
        write_split(out / "splits" / f"{name}.csv", part)
    print(f"train={len(tr)} val={len(va)} test={len(te)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(CLASSES), args.arch, pretrained=not args.no_pretrained, freeze_until=args.freeze_until).to(device)
    total, trainable = count_parameters(model)
    print(f"{args.arch}: {total / 1e6:.1f}M params, {trainable / 1e6:.1f}M trainable, device={device}")

    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    train_dl = DataLoader(ClipDataset(tr, args.frames, args.size, train=True), batch_size=args.batch, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(ClipDataset(va, args.frames, args.size), batch_size=args.batch, **kw)
    test_dl = DataLoader(ClipDataset(te, args.frames, args.size), batch_size=args.batch, **kw)

    weights = torch.tensor(class_weights(tr, len(CLASSES)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * max(1, len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, len(train_dl))) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best_f1, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        val = evaluate(model, val_dl, device)
        history.append({"epoch": epoch, "loss": running / max(1, len(train_dl)),
                        "val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        print(f"epoch {epoch}: loss={history[-1]['loss']:.3f} val_acc={val['accuracy']:.3f} "
              f"val_f1={val['macro_f1']:.3f} ({time.time() - t0:.0f}s)")
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            torch.save({"arch": args.arch, "classes": CLASSES, "frames": args.frames, "size": args.size,
                        "state_dict": model.state_dict()}, out / "best.pt")

    ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    test = evaluate(model, test_dl, device)
    result = {"arch": args.arch, "best_val_macro_f1": best_f1, "test": test, "history": history}
    segments_file = Path(args.data) / "segments.json" if args.data else None
    if segments_file and segments_file.exists():
        from .classifier import CNNClassifier
        from .eval_segments import evaluate_segments, load_segments

        clf = CNNClassifier(str(out / "best.pt"), device=str(device))
        result["segments"] = evaluate_segments(clf, load_segments(segments_file), args.data, only={s.path for s in te})
        seg = result["segments"]
        print(f"segments (test split, {seg['n_videos']} videos): mean peak IoU={seg['mean_peak_iou']} "
              f"detection@{seg['iou_threshold']}={seg['detection_rate']} window AUC={seg['mean_window_auc']} "
              f"false alarms={seg['false_alarm_rate']}")
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"test accuracy={test['accuracy']:.3f} macro_f1={test['macro_f1']:.3f}")
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Fine-tune a 3D CNN for incident classification")
    ap.add_argument("--data", help="dataset root with one folder per class")
    ap.add_argument("--splits", help="folder with train/val/test.csv (overrides --data split)")
    ap.add_argument("--out", default="runs/r3d18")
    ap.add_argument("--arch", default="r3d_18", choices=["r3d_18", "r2plus1d_18", "mc3_18"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--freeze-until", default="layer3", help="first block to train; 'none' trains everything")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.freeze_until == "none":
        args.freeze_until = None
    if not args.data and not args.splits:
        ap.error("--data or --splits is required")
    return args


if __name__ == "__main__":
    train(parse_args())
