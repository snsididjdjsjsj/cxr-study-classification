"""Exercise training, serialization and replay on generated geometric patterns."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .pipeline import main as pipeline


def generate(root, split, count):
    rng = np.random.default_rng(17 if split == "train" else 42)
    path = root / f"{split}.jsonl"
    with path.open("x", encoding="utf-8") as f:
        for i in range(count):
            sid = f"{split}-{i:03d}"
            labels = [int((i // 2 + k * 3) % 7 < 3) for k in range(10)]
            images = []
            for j in range(1 + i % 2):
                image = rng.integers(0, 50, size=(64, 64), dtype=np.uint8)
                for k, label in enumerate(labels):
                    x, y = 4 + k % 5 * 12, 10 + 28 * (k // 5)
                    if label:
                        image[y : y + 12, x : x + 8] += 160
                images.append(f"{sid}-{j}.png")
                Image.fromarray(image).save(root / images[-1])
            row = {
                "study_id": sid,
                "patient_id": f"{split}-p{i // 2}",
                "images": images,
                "labels": labels,
            }
            print(json.dumps(row), file=f)
    return str(path)


def run(root):
    torch.set_num_threads(2)
    root.mkdir(parents=True, exist_ok=False)
    train, valid = generate(root, "train", 32), generate(root, "valid", 16)
    out = root / "model"
    print("Synthetic patterns only. Scores are a pipeline check.")
    pipeline(
        [
            "train",
            "--train",
            train,
            "--valid",
            valid,
            "--out",
            str(out),
            "--size",
            "64",
            "--encoder-lr",
            "0.001",
            "--epochs",
            "2",
            "--single-probability",
            "0.5",
        ]
    )
    replay = root / "replay.csv"
    pipeline(
        [
            "predict",
            "--manifest",
            valid,
            "--checkpoint",
            str(out / "best.safetensors"),
            "--out",
            str(replay),
        ]
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(out / "predictions.csv"), pd.read_csv(replay), check_exact=True
    )
    print(f"Replay matched all 16 studies and 10 labels. Outputs in {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/demo"))
    run(parser.parse_args().out)
