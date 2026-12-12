"""One record per study. Flatten images only at the batch boundary."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Study:
    study_id: str
    patient_id: str
    images: tuple[Path, ...]
    labels: tuple[int, ...] | None


def read_manifest(path: Path, *, labeled=True) -> list[Study]:
    root = path.resolve().parent
    records, studies, seen = [], set(), set()
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        sid, pid = row["study_id"], row["patient_id"]
        if not all(isinstance(x, str) and x and x == x.strip() for x in (sid, pid)):
            raise ValueError(f"Invalid ID on line {i}")
        if sid in studies:
            raise ValueError(f"Duplicate study on line {i}")
        studies.add(sid)
        if not isinstance(row["images"], list) or not row["images"]:
            raise ValueError(f"Expected a nonempty image list on line {i}")
        paths = []
        for item in row["images"]:
            image = (root / item).resolve()
            if Path(item).is_absolute() or not image.is_relative_to(root) or not image.is_file():
                raise ValueError(f"Expected a local image under the manifest directory on line {i}")
            if image in seen:
                raise ValueError(f"Repeated image path on line {i}")
            paths.append(image)
            seen.add(image)
        labels = row.get("labels")
        if (labeled or labels is not None) and (
            not isinstance(labels, list)
            or len(labels) != 10
            or any(type(v) is not int or v not in (0, 1) for v in labels)
        ):
            raise ValueError(f"Expected ten binary labels on line {i}")
        records.append(Study(sid, pid, tuple(paths), tuple(labels) if labels else None))
    if not records:
        raise ValueError("Empty manifest")
    return records


def check_disjoint(train, valid):
    for attr in ("patient_id", "study_id"):
        if {getattr(s, attr) for s in train} & {getattr(s, attr) for s in valid}:
            raise ValueError(f"Split overlap in {attr}")
    if {p for s in train for p in s.images} & {p for s in valid for p in s.images}:
        raise ValueError("Split overlap in image paths")


def load_image(path: Path, size: int, augment: bool):
    with Image.open(path) as src:
        if src.mode not in ("RGB", "L"):
            raise ValueError("Expected an 8-bit grayscale or RGB image")
        im = ImageOps.pad(src.convert("RGB"), (size, size), method=Image.Resampling.BICUBIC)
    if augment:
        side = int(size * random.uniform(0.7, 1.0))
        x, y = [random.randint(0, size - side) for _ in range(2)]
        im = im.crop((x, y, x + side, y + side)).resize((size, size), Image.Resampling.BICUBIC)
        if random.random() < 0.5:
            im = ImageOps.mirror(im)
    return torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 255


class StudyBags(Dataset):
    def __init__(self, records, size, *, train=False, single_probability=0.0):
        if not 0 <= single_probability <= 1:
            raise ValueError("Expected a probability in [0, 1]")
        self.records = records
        self.size = size
        self.train = train
        self.single_probability = single_probability

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        study = self.records[index]
        paths = study.images
        if self.train and len(paths) > 1 and random.random() < self.single_probability:
            paths = (random.choice(paths),)
        return torch.stack([load_image(p, self.size, self.train) for p in paths]), study


def collate(items):
    images, studies = zip(*items)
    counts = torch.tensor([len(bag) for bag in images])
    index = torch.repeat_interleave(torch.arange(len(studies)), counts)
    return torch.cat(images), index, counts, studies
