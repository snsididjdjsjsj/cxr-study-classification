"""CPU benchmark using all 14 labels and the original ChestMNIST splits.

Data and checksum: https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py
The images are individual frontal views. This tests the loss, not view sampling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from src.model import CSRA, asymmetric_loss

URL = "https://zenodo.org/records/10519652/files/chestmnist.npz?download=1"
MD5 = "02c8a6516a18b556561a56cbdd36c4a8"
SIZES = {"train": 78468, "val": 11219, "test": 22433}
LABELS = [
    "atelectasis",
    "cardiomegaly",
    "effusion",
    "infiltration",
    "mass",
    "nodule",
    "pneumonia",
    "pneumothorax",
    "consolidation",
    "edema",
    "emphysema",
    "fibrosis",
    "pleural",
    "hernia",
]
SEEDS = (17, 29, 43)
EPOCHS = 3
BATCH = 256


def verify(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != MD5:
            raise ValueError("ChestMNIST checksum mismatch")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            partial = Path(temp.name)
        try:
            with urlopen(URL, timeout=180) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            verify(partial)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    return verify(path)


def read_split(data, name):
    x, y = data[name + "_images"], data[name + "_labels"]
    if x.shape != (SIZES[name], 28, 28) or x.dtype != np.uint8:
        raise ValueError("Invalid images")
    if y.shape != (len(x), 14) or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid labels")
    return torch.from_numpy(x), torch.from_numpy(y).float()


def model():
    return nn.Sequential(
        nn.Conv2d(1, 16, 5, stride=2, padding=2),
        nn.GELU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1),
        nn.GELU(),
        nn.BatchNorm2d(32),
        CSRA(32, classes=14),
    )


def pixels(x):
    return x[:, None].float() / 127.5 - 1


@torch.inference_mode()
def evaluate(net, split):
    net.eval()
    x, y = split
    scores = torch.cat([net(pixels(batch)).sigmoid() for batch in x.split(BATCH)]).numpy()
    auc = roc_auc_score(y.numpy(), scores, average=None)
    ap = average_precision_score(y.numpy(), scores, average=None)
    return {
        "macro_auc": float(auc.mean()),
        "macro_ap": float(ap.mean()),
        "auc": auc.tolist(),
        "ap": ap.tolist(),
    }


def run(data, seed, name):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    net = model()
    loss = nn.BCEWithLogitsLoss() if name == "bce" else asymmetric_loss
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    x, y = data["train"]
    best = -1
    history = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        for idx in torch.randperm(len(x), generator=order).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            objective = loss(net(pixels(x[idx])), y[idx])
            objective.backward()
            optimizer.step()
        score = evaluate(net, data["val"])["macro_auc"]
        history.append(score)
        print(f"{name} seed {seed} epoch {epoch} validation AUROC {score:.6f}", flush=True)
        if score > best:
            best = score
            state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return {
        "seed": seed,
        "loss": name,
        "validation": history,
        "selected_epoch": history.index(best) + 1,
        "test": evaluate(net, data["test"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/chestmnist.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/chestmnist.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    checksum = fetch(args.data)
    with np.load(args.data, allow_pickle=False) as src:
        data = {name: read_split(src, name) for name in SIZES}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    results = {
        "source": URL,
        "sha256": checksum,
        "counts": SIZES,
        "labels": LABELS,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "epochs": EPOCHS,
        "batch": BATCH,
        "runs": [],
    }
    for seed in SEEDS:
        for name in ("bce", "asl"):
            results["runs"].append(run(data, seed, name))
            args.output.write_text(
                json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    for name in ("bce", "asl"):
        scores = [r["test"]["macro_auc"] for r in results["runs"] if r["loss"] == name]
        print(name, "test macro AUROC", scores, "mean", np.mean(scores))


if __name__ == "__main__":
    main()
