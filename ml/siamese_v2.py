"""Symmetric change model. Public inputs are RGB floats in [0, 1] for both versions."""

import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from ml.siamese_unet import ResNet34Encoder, _ConvBlock, _DecoderStage

DEFAULT_CROP = 384
CONTRAST = (0.92, 1.08)
BRIGHTNESS = (-0.025, 0.025)
GAMMA = (0.92, 1.08)


def transform(x, view, *, inverse=False):
    """A rotation followed by an optional reflection, with an exact inverse."""
    if view not in range(8):
        raise ValueError("Expected D4 index in [0, 7]")
    turns = view % 4
    if inverse:
        return (x.flip(-1) if view >= 4 else x).rot90(-turns, (-2, -1))
    x = x.rot90(turns, (-2, -1))
    return x.flip(-1) if view >= 4 else x


def align_pair(a, b):
    """Move both dates to their shared channel moments, preserving swap symmetry."""

    def moments(x):
        std, mean = torch.std_mean(x, dim=(-2, -1), keepdim=True, correction=0)
        return std.clamp_min(0.02), mean

    sa, ma = moments(a)
    sb, mb = moments(b)
    mean, scale = (ma + mb) / 2, (sa + sb) / 2
    return tuple(
        ((x - m) * (scale / s) + mean).clamp(0, 1)
        for x, m, s in ((a, ma, sa), (b, mb, sb))
    )


def augment_pair(sample, rng, size=DEFAULT_CROP, *, jitter=True):
    """One crop and orientation per sample. Nearest resampling keeps labels binary."""
    a, b, y = sample
    if (
        a.ndim != 3
        or a.size(0) != 3
        or a.shape != b.shape
        or y.shape != (1, *a.shape[-2:])
    ):
        raise ValueError("Expected two aligned CHW RGB dates and a 1HW mask")
    side = min(a.shape[-2:])
    if not 0 < size <= side:
        raise ValueError("Expected aligned dates and mask with a valid crop size")
    width = rng.choice((size, side))
    top = rng.randrange(a.size(-2) - width + 1)
    left = rng.randrange(a.size(-1) - width + 1)
    view = rng.randrange(8)
    a, b, y = (
        transform(x[:, top : top + width, left : left + width], view) for x in sample
    )
    if width != size:
        a, b = F.interpolate(
            torch.stack((a, b)),
            size=size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        y = F.interpolate(y[None], size=size, mode="nearest-exact")[0]
    if rng.randrange(2):
        a, b = b, a

    def adjust(x):
        contrast = rng.uniform(*CONTRAST)
        offset = rng.uniform(*BRIGHTNESS)
        gamma = rng.uniform(*GAMMA)
        return ((x - 0.5) * contrast + 0.5 + offset).clamp(0, 1).pow(gamma)

    return (adjust(a), adjust(b), y) if jitter else (a, b, y)


class AugmentedPairs(Dataset):
    """Draw from a private RNG per epoch and index, independent of shuffle order."""

    def __init__(self, source, seed, *, size=DEFAULT_CROP, jitter=True):
        if any(p.split != "train" for p in source.pairs):
            raise ValueError("Augmentation requires train pairs")
        self.source, self.seed, self.epoch = source, seed, 0
        self.size, self.jitter = size, jitter

    def recipe(self):
        return {
            "crop_sizes": [self.size, "short_side"],
            "output_size": self.size,
            "orientation": "uniform_d4",
            "swap_probability": 0.5,
            "per_date_jitter": {
                "brightness": list(BRIGHTNESS),
                "contrast": list(CONTRAST),
                "gamma": list(GAMMA),
            }
            if self.jitter
            else None,
        }

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        rng = random.Random(f"{self.seed}:{self.epoch}:{index}")
        return augment_pair(self.source[index], rng, self.size, jitter=self.jitter)


def projection(in_channels, out_channels, dilation=0):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            3 if dilation else 1,
            dilation=dilation or 1,
            padding=dilation,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SymmetricFusion(nn.Module):
    def __init__(self, channels, out):
        super().__init__()
        self.mix = projection(3 * channels, out)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out, out // 8, 1),
            nn.ReLU(),
            nn.Conv2d(out // 8, out, 1),
            nn.Sigmoid(),
        )

    def forward(self, a, b):
        x = self.mix(torch.cat(((a - b).abs(), a * b, (a + b) / 2), dim=1))
        return x * self.attention(x)


class SiameseV2(nn.Module):
    """Shared ResNet-34 with atrous spatial pyramid pooling and an edge skip."""

    architecture = "siamese_unet_v2"
    model_version = "siamese-unet-resnet34-2.0.0"

    def __init__(self, *, pretrained=False, align=False):
        super().__init__()
        self.align = align
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        self.encoder = ResNet34Encoder(pretrained=pretrained)
        self.fusions = nn.ModuleList(
            SymmetricFusion(c, out)
            for c, out in zip((64, 64, 128, 256, 512), (32, 64, 96, 128, 256))
        )
        self.context = nn.ModuleList(projection(256, 64, rate) for rate in (0, 1, 3, 6))
        self.decoder = nn.ModuleList(
            [
                _DecoderStage(256, 128, 128),
                _DecoderStage(128, 96, 96),
                _DecoderStage(96, 64, 64),
                _DecoderStage(64, 32, 32),
            ]
        )
        self.edges = projection(4, 8, 1)
        self.head = nn.Sequential(_ConvBlock(40, 16), nn.Conv2d(16, 1, 1))

    def forward(self, a, b):
        if a.shape != b.shape or a.ndim != 4 or a.size(1) != 3:
            raise ValueError("Expected aligned NCHW RGB pairs")
        if self.align:
            a, b = align_pair(a, b)
        # A single encoder pass gives BatchNorm the same distribution for both dates.
        features = self.encoder((torch.cat((a, b)) - self.mean) / self.std)
        skips = [f(*x.chunk(2)) for f, x in zip(self.fusions, features)]
        x = torch.cat([branch(skips[-1]) for branch in self.context], dim=1)
        for stage, skip in zip(self.decoder, reversed(skips[:-1])):
            x = stage(x, skip)
        x = F.interpolate(x, a.shape[-2:], mode="bilinear", align_corners=False)
        diff = a - b
        exg = 2 * diff[:, 1:2] - diff[:, :1] - diff[:, 2:]
        edge = self.edges(torch.cat((diff.abs(), exg.abs()), dim=1))
        return self.head(torch.cat((x, edge), dim=1))

    @torch.no_grad()
    def predict_raw_score_map(self, before, after):
        was_training = self.training
        try:
            return self.eval()(before, after).sigmoid()
        finally:
            self.train(was_training)
