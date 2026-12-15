"""Sleep-stage classifiers built on the TopoScale-EEG shared encoder.

The encoder is the *unmodified* ``backbone/model.py`` from the TopoScaleEEG
repository and is initialized from ``backbone/best_encoder.pt`` when supplied.
A 30 s epoch (2 leads x 3000 samples at 100 Hz) becomes [B, 2, 60, 128]; a
task-specific head then aggregates it to five sleep stages.

Variants:
  base : average pool channel and time (canonical baseline)
  attn : average pool channel, temporal attention pool (SL-04 in the guide)
  gru  : average pool channel, BiGRU + temporal attention (SL-05)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

# Works both when executed from sleep_staging/ and from the project root.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from backbone.model import Encoder
except ModuleNotFoundError as exc:  # pragma: no cover - clearer error for users
    raise ModuleNotFoundError(
        "Could not import backbone.model.Encoder. Keep the project layout "
        "with backbone/model.py next to sleep_staging/, or copy the shared "
        "encoder into a backbone/ package at the repository root."
    ) from exc

DEFAULT_MODEL_ARGS = {"dim": 128, "depth": 4, "heads": 4, "single": False}
ENCODER_OUT_DIM = 128


def _read_encoder_checkpoint(path):
    """Load a TopoScale encoder checkpoint on CPU."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"pretrained encoder not found: {path}. Download "
            "backbone/best_encoder.pt from the TopoScaleEEG repository or pass "
            "--no-pretrained."
        )
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Older/user checkpoints can contain objects that weights_only rejects.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "encoder" not in checkpoint:
        raise ValueError(f"{path} is not a TopoScale encoder checkpoint (missing 'encoder')")
    return checkpoint


def load_encoder(pretrained_path=None):
    """Create the shared encoder and optionally load pretrained weights."""
    if pretrained_path is None:
        return Encoder(**DEFAULT_MODEL_ARGS)
    checkpoint = _read_encoder_checkpoint(pretrained_path)
    model_args = dict(DEFAULT_MODEL_ARGS)
    model_args.update(checkpoint.get("model_args") or {})
    encoder = Encoder(**model_args)
    encoder.load_state_dict(checkpoint["encoder"], strict=True)
    return encoder


def _head(dim, dropout, num_classes):
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Dropout(dropout),
        nn.Linear(dim, num_classes),
    )


class SleepClassifier(nn.Module):
    """Canonical baseline: mean-pool encoder tokens, then a linear head."""

    def __init__(self, pretrained_path=None, dropout=0.3, num_classes=5):
        super().__init__()
        self.encoder = load_encoder(pretrained_path)
        self.classifier = _head(ENCODER_OUT_DIM, dropout, num_classes)

    def encode(self, x):
        # [B, 2, 60, 128] -> [B, 128]
        return self.encoder(x).mean(dim=(1, 2))

    def forward(self, x):
        return self.classifier(self.encode(x))


class SleepClassifierAttn(SleepClassifier):
    """Temporal attention pooling over the 60 time tokens."""

    def __init__(self, pretrained_path=None, dropout=0.3, num_classes=5):
        super().__init__(pretrained_path, dropout, num_classes)
        self.attention = nn.Sequential(
            nn.Linear(ENCODER_OUT_DIM, 64), nn.Tanh(), nn.Linear(64, 1),
        )

    def encode(self, x):
        tokens = self.encoder(x).mean(dim=1)             # [B, T, 128]
        weights = torch.softmax(self.attention(tokens), dim=1)  # [B, T, 1]
        return (tokens * weights).sum(dim=1)

    def forward(self, x):
        return self.classifier(self.encode(x))


class SleepClassifierGRU(SleepClassifier):
    """BiGRU temporal encoder followed by attention pooling."""

    def __init__(self, pretrained_path=None, dropout=0.3, num_classes=5, hidden=64):
        super().__init__(pretrained_path, dropout, num_classes)
        self.gru = nn.GRU(
            ENCODER_OUT_DIM, hidden, num_layers=1, batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1),
        )
        self.classifier = _head(2 * hidden, dropout, num_classes)

    def encode(self, x):
        tokens = self.encoder(x).mean(dim=1)             # [B, T, 128]
        out, _ = self.gru(tokens)                         # [B, T, 2*hidden]
        weights = torch.softmax(self.attention(out), dim=1)
        return (out * weights).sum(dim=1)

    def forward(self, x):
        return self.classifier(self.encode(x))


VARIANTS = {
    "base": SleepClassifier,
    "attn": SleepClassifierAttn,
    "gru": SleepClassifierGRU,
}


def build_classifier(variant="base", pretrained_path=None, **kwargs):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choices: {sorted(VARIANTS)}")
    return VARIANTS[variant](pretrained_path=pretrained_path, **kwargs)


def classifier_kwargs(variant, dropout=0.3, num_classes=5, hidden=64):
    """The constructor kwargs needed to rebuild a checkpointed classifier."""
    kwargs = {"dropout": dropout, "num_classes": num_classes}
    if variant == "gru":
        kwargs["hidden"] = hidden
    return kwargs
