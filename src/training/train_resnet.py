"""Train ResNetMeanPool or ResNetGRU on the local HMDB51 frame dataset."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights
from tqdm.auto import tqdm

from .. import config
from ..data.dataset import HMDB51Dataset, collate_fn
from ..data.resnet_transforms import ResNetVideoTransform
from ..models.resnet import ResNetGRU, ResNetMeanPool


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["meanpool", "gru"], default="meanpool")
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--run-name", help="Unique filename prefix; defaults to model + timestamp")
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--backbone-mode", choices=["frozen", "layer4", "full"], default="frozen")
    parser.add_argument("--freeze-epochs", type=int, default=0,
                        help="Warm up the head before enabling layer4/full fine-tuning")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--num-frames", type=int, default=config.NUM_FRAMES)
    parser.add_argument("--frame-stride", type=int, default=config.FRAME_STRIDE)
    parser.add_argument("--image-size", type=int, default=config.IMG_SIZE)
    parser.add_argument("--hidden-dim", type=int, default=768)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--projection-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--val-ratio", type=float, default=config.VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=config.TEST_RATIO)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    for key in ("epochs", "batch_size", "num_frames", "frame_stride", "image_size",
                "hidden_dim", "num_layers", "patience"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.num_workers < 0 or args.freeze_epochs < 0:
        parser.error("--num-workers and --freeze-epochs must be nonnegative")
    if not (0 < args.val_ratio < 1 and 0 < args.test_ratio < 1
            and args.val_ratio + args.test_ratio < 1):
        parser.error("Validation/test ratios must be positive and sum to less than 1")
    if not 0 <= args.dropout < 1 or args.lr <= 0 or args.backbone_lr <= 0:
        parser.error("Dropout must be in [0, 1); learning rates must be positive")
    if args.weight_decay < 0 or args.min_delta < 0:
        parser.error("Weight decay and min delta must be nonnegative")
    if args.projection_dim is not None and (args.projection_dim < 1 or args.model != "gru"):
        parser.error("--projection-dim requires --model gru and a positive dimension")
    if args.freeze_epochs and (args.backbone_mode == "frozen" or args.freeze_epochs >= args.epochs):
        parser.error("Warm-up requires layer4/full mode and --freeze-epochs < --epochs")
    if args.run_name and (Path(args.run_name).name != args.run_name or args.run_name in {".", ".."}):
        parser.error("--run-name must be a filename prefix without directories")
    return args


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        progress = tqdm(loader, desc="Train" if training else "Evaluate", leave=False)
        for videos, labels in progress:
            videos = videos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(videos)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite loss; check inputs and learning rate")
            if training:
                loss.backward()
                optimizer.step()
            count = labels.size(0)
            total_loss += loss.item() * count
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += count
            progress.set_postfix(loss=f"{total_loss / total:.4f}", acc=f"{correct / total:.4f}")
    if total == 0:
        raise RuntimeError("DataLoader is empty")
    return total_loss / total, correct / total


def save_plot(history, destination):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 4))
    axes = figure.subplots(1, 2)
    epochs = range(1, len(history["train_loss"]) + 1)
    for axis, metric in zip(axes, ("loss", "acc")):
        for split in ("train", "val"):
            axis.plot(epochs, history[f"{split}_{metric}"], label=split)
        axis.set(xlabel="Epoch", ylabel="Accuracy" if metric == "acc" else "Loss")
        axis.legend()
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination)


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    run_name = args.run_name or f"resnet50_{args.model}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    paths = {
        "checkpoint": args.output_dir / "checkpoints" / f"{run_name}_best.pt",
        "history": args.output_dir / "history" / f"{run_name}_history.json",
        "figure": args.output_dir / "figures" / f"{run_name}.png",
    }
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"Run already exists; choose a different --run-name: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)

    datasets, loaders = {}, {}
    for split in ("train", "val", "test"):
        dataset = HMDB51Dataset(
            root=args.data_root, split=split, num_frames=args.num_frames,
            frame_stride=args.frame_stride, image_size=args.image_size,
            val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed,
        )
        dataset.transform = ResNetVideoTransform(split == "train", args.image_size)
        datasets[split] = dataset
        loaders[split] = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=split == "train",
            num_workers=args.num_workers, collate_fn=collate_fn,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(args.seed),
        )
    print("Clips:", {split: len(ds) for split, ds in datasets.items()}, flush=True)

    weights = ResNet50_Weights.IMAGENET1K_V2 if args.weights == "imagenet" else None
    initial_mode = "frozen" if args.freeze_epochs else args.backbone_mode
    model_kwargs = dict(num_classes=len(datasets["train"].classes), dropout=args.dropout)
    if args.model == "gru":
        model_kwargs.update(hidden_dim=args.hidden_dim, num_layers=args.num_layers,
                            projection_dim=args.projection_dim)
    model_cls = ResNetGRU if args.model == "gru" else ResNetMeanPool
    model = model_cls(**model_kwargs, weights=weights, backbone_mode=initial_mode).to(device)
    backbone_params = list(model.encoder.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    # Keep frozen parameters in their own group so unfreezing preserves head optimizer state.
    optimizer = torch.optim.AdamW([
        {"params": head_params, "lr": args.lr},
        {"params": backbone_params, "lr": args.backbone_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    history = {key: [] for key in ("train_loss", "train_acc", "val_loss", "val_acc", "train_time")}
    history.update(config=settings, classes=datasets["train"].classes, run_name=run_name)
    best_acc, patience_best, stale = -math.inf, -math.inf, 0

    for epoch in range(1, args.epochs + 1):
        if args.freeze_epochs and epoch == args.freeze_epochs + 1:
            model.set_backbone_mode(args.backbone_mode)
            stale, patience_best = 0, -math.inf
        print(f"Epoch {epoch}/{args.epochs}; backbone={model.encoder.backbone_mode}", flush=True)
        started = time.monotonic()
        train_loss, train_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        duration = time.monotonic() - started
        val_loss, val_acc = run_epoch(model, loaders["val"], criterion, device)
        for key, value in dict(train_loss=train_loss, train_acc=train_acc,
                               val_loss=val_loss, val_acc=val_acc, train_time=duration).items():
            history[key].append(value)
        # Always save the actual best checkpoint, including zero-accuracy first epochs.
        if val_acc > best_acc:
            best_acc = val_acc
            history["best_epoch"] = epoch
            torch.save({
                "model_state_dict": model.state_dict(), "model": args.model,
                "model_kwargs": model_kwargs, "epoch": epoch, "val_acc": val_acc,
                "classes": datasets["train"].classes, "config": settings,
            }, paths["checkpoint"])
        if val_acc > patience_best + args.min_delta:
            patience_best, stale = val_acc, 0
        else:
            stale += 1
        scheduler.step()
        paths["history"].write_text(json.dumps(history, indent=2) + "\n")
        print(f"Train loss={train_loss:.4f} acc={train_acc:.4f}; "
              f"val loss={val_loss:.4f} acc={val_acc:.4f}", flush=True)
        if epoch > args.freeze_epochs and stale >= args.patience:
            print("Early stopping", flush=True)
            break

    checkpoint = torch.load(paths["checkpoint"], map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = run_epoch(model, loaders["test"], criterion, device)
    history.update(test_loss=test_loss, test_acc=test_acc, best_val_acc=best_acc)
    paths["history"].write_text(json.dumps(history, indent=2) + "\n")
    save_plot(history, paths["figure"])
    print(f"Best val acc={best_acc:.4f}; test loss={test_loss:.4f} acc={test_acc:.4f}", flush=True)
    print("Saved:", {key: str(path) for key, path in paths.items()}, flush=True)
    return paths


if __name__ == "__main__":
    main()
