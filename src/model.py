"""Shared image encoder, class-specific spatial attention and study pooling."""

import torch
from safetensors.torch import load_file
from torch import nn


class CSRA(nn.Module):
    """Class-specific residual attention head (lambda=0.1), 10 classes."""

    def __init__(self, dim: int, classes: int = 10, lam: float = 0.1):
        super().__init__()
        self.lam = lam
        self.classifier = nn.Linear(dim, classes)
        self.conv_att = nn.Conv2d(dim, classes, kernel_size=1, bias=False)
        self.softmax = nn.Softmax(dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        gap = self.classifier(x.mean(dim=(2, 3)))
        att = self.softmax(self.conv_att(x).view(b, self.size_classes, h * w))
        csra_feat = torch.bmm(att, x.reshape(b, c, h * w).permute(0, 2, 1))
        csra = (csra_feat * self.classifier.weight.unsqueeze(0)).sum(2) + self.classifier.bias
        return gap + self.lam * csra

    @property
    def size_classes(self) -> int:
        return self.classifier.out_features


def asymmetric_loss(logits, target):
    """ASL variant with a positive-count denominator and bounded negative log term."""
    prob = logits.float().sigmoid()
    pos = -target * prob.clamp_min(1e-6).log()
    neg = -(1 - target) * (1 - prob).clamp_min(0.05).log() * prob.pow(4)
    return pos.sum() / target.sum().clamp_min(1) + neg.mean()


def mean_logits(logits, index, counts):
    """Collapse image rows into study rows before applying a sigmoid."""
    sums = logits.new_zeros((len(counts), logits.shape[1]))
    return sums.index_add(0, index, logits) / counts[:, None]


class StudyModel(nn.Module):
    def __init__(self, arch="tiny", *, pretrained=False):
        super().__init__()
        if arch == "tiny":
            if pretrained:
                raise ValueError("No pretrained weights for the synthetic demo encoder")
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2),
                nn.GELU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),
                nn.GELU(),
            )
            dim = 32
        elif arch == "convnextv2_base":
            import timm

            self.backbone = timm.create_model(
                arch, pretrained=pretrained, num_classes=0, global_pool="", drop_path_rate=0.2
            )
            dim = self.backbone.num_features
        else:
            raise ValueError(f"Unknown encoder {arch}")
        self.bn = nn.BatchNorm2d(dim)
        self.head = CSRA(dim)
        for key, values in (("mean", [0.485, 0.456, 0.406]), ("std", [0.229, 0.224, 0.225])):
            self.register_buffer(key, torch.tensor(values).view(1, 3, 1, 1), persistent=False)

    def initialize_encoder(self, path):
        """Load a local encoder and optional BN statistics, leaving the head fresh."""
        state = load_file(str(path))
        for prefix, layer in (("backbone.", self.backbone), ("bn.", self.bn)):
            part = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
            if part or prefix == "backbone.":
                layer.load_state_dict(part, strict=True)

    def forward(self, images, index, counts, image_batch=4):
        chunks = []
        for x in images.split(image_batch):
            features = self.backbone((x - self.mean) / self.std)
            chunks.append(self.head(self.bn(features)).float())
        return mean_logits(torch.cat(chunks), index, counts)
