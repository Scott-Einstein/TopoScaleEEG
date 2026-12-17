"""Sleep-stage classifiers built on the TopoScale-EEG shared encoder.

The encoder is the *unmodified* ``backbone/model.py`` from the TopoScaleEEG
repository and is initialized from the motor-imagery checkpoint
``backbone/best_motor_model.pt`` (or an encoder-only checkpoint). A 30 s epoch
(2 leads x 3000 samples at 100 Hz) becomes [B, 2, 60, 128]; a task-specific
head then aggregates it to five sleep stages.

Variants:
  base : average pool channel and time (v1 canonical baseline)
  attn : average pool channel, temporal attention pool (v1 SL-04)
  gru  : average pool channel, BiGRU + temporal attention (v1 SL-05)

v2 K=9 sequence model:
  WindowFeatureExtractor  : frozen encoder -> one 128-d feature per 30 s window
  SequenceSleepClassifier : BiGRU over 9 consecutive window features,
                            predicting the center window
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
    """Load a TopoScale encoder or motor-model checkpoint on CPU."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"pretrained checkpoint not found: {path}. Place "
            "backbone/best_motor_model.pt in the project or pass --pretrained "
            "with another TopoScale encoder/motor checkpoint."
        )
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Older/user checkpoints can contain objects that weights_only rejects.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{path} is not a TopoScale checkpoint")
    # Encoder-only checkpoints store ``encoder``; task checkpoints written by
    # the motor/mixed training code store the encoder inside ``model`` with an
    # ``encoder.`` prefix. Both are accepted here.
    if "encoder" not in checkpoint and not (
        isinstance(checkpoint.get("model"), dict)
        and any(key.startswith("encoder.") for key in checkpoint["model"])
    ):
        raise ValueError(
            f"{path} is not a TopoScale checkpoint (neither 'encoder' nor "
            "'model' with encoder.* weights found)"
        )
    return checkpoint


def _encoder_state_dict(checkpoint):
    """Return a plain encoder state dict from either checkpoint layout."""
    if "encoder" in checkpoint:
        return checkpoint["encoder"]
    model = checkpoint["model"]
    return {
        key[len("encoder."):]: value
        for key, value in model.items()
        if key.startswith("encoder.")
    }


def load_encoder(pretrained_path=None):
    """Create the shared encoder and optionally load pretrained weights."""
    if pretrained_path is None:
        return Encoder(**DEFAULT_MODEL_ARGS)
    checkpoint = _read_encoder_checkpoint(pretrained_path)
    model_args = dict(DEFAULT_MODEL_ARGS)
    model_args.update(checkpoint.get("model_args") or {})
    encoder = Encoder(**model_args)
    encoder.load_state_dict(_encoder_state_dict(checkpoint), strict=True)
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


# ---------------------------------------------------------------------------
# K-window sequence model (SL-06)
# ---------------------------------------------------------------------------
class WindowFeatureExtractor(nn.Module):
    """Frozen TopoScale encoder wrapper producing one 128-d feature per epoch."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.dim = int(encoder.dim)

    def forward(self, x):
        # [B, 2, 3000] -> [B, 2, 60, 128] -> [B, 128]
        return self.encoder(x).mean(dim=(1, 2))


def load_feature_extractor(pretrained_path):
    """Build the frozen encoder wrapper used for feature-cache extraction."""
    return WindowFeatureExtractor(load_encoder(pretrained_path))


class SequenceSleepClassifier(nn.Module):
    """BiGRU over K consecutive epoch features, predicting the center epoch.

    The head sees the BiGRU state at the center step, an attention-pooled
    summary of all K steps, and the center encoder feature itself. This keeps
    direct access to the current window while allowing past/future context
    to correct ambiguous N1 and N3 boundaries.
    """

    def __init__(self, input_dim=128, context=9, hidden=128, layers=2,
                 dropout=0.3, num_classes=5):
        super().__init__()
        if context < 1 or context % 2 == 0:
            raise ValueError("context must be a positive odd integer")
        self.context = int(context)
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.gru = nn.GRU(
            self.input_dim, self.hidden, num_layers=layers, batch_first=True,
            bidirectional=True, dropout=dropout if layers > 1 else 0.0,
        )
        self.attention = nn.Sequential(
            nn.Linear(2 * self.hidden, max(32, self.hidden // 2)), nn.Tanh(),
            nn.Linear(max(32, self.hidden // 2), 1),
        )
        feature_dim = 4 * self.hidden + self.input_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, self.hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden, num_classes),
        )

    def forward(self, x):
        # x: [B, K, input_dim], K must be self.context.
        if x.shape[1] != self.context:
            raise ValueError(
                f"expected context length {self.context}, got {x.shape[1]}"
            )
        outputs, _ = self.gru(x)                         # [B, K, 2H]
        center = outputs[:, self.context // 2]
        weights = torch.softmax(self.attention(outputs), dim=1)
        pooled = (outputs * weights).sum(dim=1)
        raw_center = x[:, self.context // 2]
        feature = torch.cat((center, pooled, raw_center), dim=-1)
        return self.classifier(feature)


def build_sequence_classifier(context=9, input_dim=128, hidden=128, layers=2,
                              dropout=0.3, num_classes=5):
    return SequenceSleepClassifier(
        input_dim=input_dim, context=context, hidden=hidden, layers=layers,
        dropout=dropout, num_classes=num_classes,
    )
