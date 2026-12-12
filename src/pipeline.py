"""Training and prediction share the same preprocessing and study aggregation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from .data import StudyBags, check_disjoint, collate, read_manifest
from .model import StudyModel, asymmetric_loss
from .study_metrics import CLASS_COLUMNS, evaluate_studies


def matrix(studies, values):
    frame = pd.DataFrame(values, columns=CLASS_COLUMNS)
    frame.insert(0, "Study_id", [s.study_id for s in studies])
    return frame


@torch.inference_mode()
def predict(model, studies, size, device, batch_size, image_batch):
    loader = DataLoader(StudyBags(studies, size), batch_size=batch_size, collate_fn=collate)
    model.eval()
    rows = []
    for pixels, index, counts, _ in loader:
        logits = model(pixels.to(device), index.to(device), counts.to(device), image_batch)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        rows.append(logits.sigmoid().cpu())
    return matrix(studies, torch.cat(rows).numpy())


def fit(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = read_manifest(args.train)
    valid = read_manifest(args.valid)
    check_disjoint(train, valid)
    truth = matrix(valid, [s.labels for s in valid])
    evaluate_studies(truth, truth)  # Fail early for a degenerate validation label.
    loader = DataLoader(
        StudyBags(train, args.size, train=True, single_probability=args.single_probability),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(args.seed),
    )
    model = StudyModel(args.arch, pretrained=args.pretrained)
    if args.encoder:
        model.initialize_encoder(args.encoder)
    model.to(args.device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.encoder_lr},
            {"params": [*model.bn.parameters(), *model.head.parameters()], "lr": args.head_lr},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * len(loader))
    args.out.mkdir(parents=True, exist_ok=False)
    config = {k: v.name if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    truth.to_csv(args.out / "targets.csv", index=False)
    pd.DataFrame(
        {
            "Study_id": [s.study_id for s in valid],
            "Subject_id": [s.patient_id for s in valid],
            "n_images": [len(s.images) for s in valid],
        }
    ).to_csv(args.out / "metadata.csv", index=False)
    best = -1
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for pixels, index, counts, studies in loader:
            target = torch.tensor(
                [s.labels for s in studies], device=args.device, dtype=torch.float32
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                pixels.to(args.device),
                index.to(args.device),
                counts.to(args.device),
                args.image_batch,
            )
            loss = asymmetric_loss(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(studies)
        preds = predict(model, valid, args.size, args.device, args.batch_size, args.image_batch)
        metrics = evaluate_studies(truth, preds)
        history.append({"epoch": epoch, "loss": total / len(train), **metrics})
        print(
            f"epoch {epoch}  loss {total / len(train):.4f}  macro AUROC {metrics['macro_auc']:.5f}"
        )
        if metrics["macro_auc"] > best:
            best = metrics["macro_auc"]
            save_file(
                model.state_dict(),
                str(args.out / "best.safetensors"),
                metadata={"arch": args.arch, "size": str(args.size), "epoch": str(epoch)},
            )
            preds.to_csv(args.out / "predictions.csv", index=False)
        (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def infer(args):
    with safe_open(str(args.checkpoint), framework="pt") as f:
        config = f.metadata()
    model = StudyModel(config["arch"])
    model.load_state_dict(load_file(str(args.checkpoint)), strict=True)
    records = read_manifest(args.manifest, labeled=False)
    preds = predict(
        model.to(args.device),
        records,
        int(config["size"]),
        args.device,
        args.batch_size,
        args.image_batch,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(args.out, index=False, mode="x")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--train", type=Path, required=True)
    train.add_argument("--valid", type=Path, required=True)
    train.add_argument("--arch", choices=["tiny", "convnextv2_base"], default="tiny")
    init = train.add_mutually_exclusive_group()
    init.add_argument("--pretrained", action="store_true", help="Download timm pretrained weights")
    init.add_argument(
        "--encoder", type=Path, help="Local safetensors with backbone.* and optional bn.*"
    )
    train.add_argument("--epochs", type=int, default=4)
    train.add_argument("--size", type=int, default=512)
    train.add_argument("--single-probability", type=float, default=0.0)
    train.add_argument("--encoder-lr", type=float, default=1e-5)
    train.add_argument("--head-lr", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=20261017)
    pred = sub.add_parser("predict")
    pred.add_argument("--manifest", type=Path, required=True)
    pred.add_argument("--checkpoint", type=Path, required=True)
    for cmd in (train, pred):
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--batch-size", type=int, default=8, help="Studies per batch")
        cmd.add_argument(
            "--image-batch", type=int, default=4, help="Images per encoder forward pass"
        )
        cmd.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.image_batch) < 1:
        parser.error("Batch sizes must be positive")
    if args.command == "train":
        if args.epochs < 1 or args.size < 64:
            parser.error("Expected positive epochs and image size >=64")
        fit(args)
    else:
        infer(args)


if __name__ == "__main__":
    main()
