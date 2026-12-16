"""MI-01 to MI-06 heads for the shared TopoScale encoder. Input is normalized EEG."""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backbone.model import Encoder
from backbone.topology import indices, motor_geometry, validate_coords


def load_pretrained(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if 'encoder' not in ckpt or 'motor' not in ckpt.get('domains', {}):
        raise ValueError(f'Expected a motor or mixed pretraining checkpoint: {path}')
    if ckpt.get('sample_rate', 100) != 100:
        raise ValueError('Expected a 100 Hz encoder')
    return ckpt


class MIClassifier(nn.Module):
    """MI-01/03 pooled, MI-02 linear probe, MI-04 channels, MI-05/06 hemispheres."""

    def __init__(self, pretrained_path=None, *, mode=3, checkpoint=None, scratch=False, window_samples=None):
        super().__init__()
        if mode not in range(1, 7):
            raise ValueError('Select MI-01 through MI-06')
        if pretrained_path is not None:
            if checkpoint is not None:
                raise ValueError('Provide one checkpoint source')
            checkpoint = load_pretrained(pretrained_path)
        ckpt = checkpoint or {}
        self.mode = mode
        self.window_samples = window_samples
        self.encoder = Encoder(**ckpt.get('model_args', {}))
        if mode != 1 and not scratch and checkpoint is not None:
            self.encoder.load_state_dict(ckpt['encoder'], strict=True)

        stats = ckpt.get('domains', {}).get('motor', {})
        names = stats.get('channels', [])
        dim = self.encoder.dim
        coords = None
        if mode >= 5:
            self.left = indices(names, ['C3', 'FC3', 'CP3'])
            self.right = indices(names, ['C4', 'FC4', 'CP4'])
        if mode == 6:
            coords = stats.get('coords')
            if coords is None:
                coords = ckpt.get('coords')
            if coords is None:
                # Legacy coordinate-free encoders learn the geometry during fine-tuning.
                coords, _ = motor_geometry(names)
            validate_coords(names, coords)
        self.register_buffer('coords', coords)
        self.register_buffer('shared', None, persistent=False)

        if mode == 2:
            self.encoder.requires_grad_(False)
            self.head = nn.Linear(dim, 2)
        elif mode == 4:
            self.head = nn.Sequential(
                nn.Linear(64 * dim, 256), nn.GELU(), nn.Dropout(.5), nn.Linear(256, 2))
        elif mode >= 5:
            self.head = nn.Sequential(
                nn.LayerNorm(3 * dim), nn.Linear(3 * dim, 128),
                nn.GELU(), nn.Dropout(.3), nn.Linear(128, 2))
        else:
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(.3), nn.Linear(dim, 2))

    def use_shared_channels(self, shared):
        """Adapt a restored model to the common EEGMMIDB/OpenBMI electrodes."""
        if self.mode >= 5:
            if not set(self.left + self.right).issubset(shared):
                raise ValueError('OpenBMI is missing a required motor electrode')
            self.left = [shared.index(i) for i in self.left]
            self.right = [shared.index(i) for i in self.right]
        if self.coords is not None:
            self.coords = self.coords[shared]
        if self.mode == 4:
            self.shared = torch.tensor(shared, device=next(self.parameters()).device)

    def features(self, x):
        if x.ndim != 3 or (self.window_samples is not None and x.size(-1) != self.window_samples):
            raise ValueError(f'Expected [batch, channels, {self.window_samples}] EEG, got {tuple(x.shape)}')
        z = self.encoder(x, coords=self.coords)
        if self.mode == 4:
            z = z.mean(dim=2)
            if self.shared is not None:
                # Missing electrodes contribute zero to the fixed-width linear head.
                aligned = z.new_zeros(z.size(0), 64, z.size(-1))
                z = aligned.index_copy_(1, self.shared, z)
            return z.flatten(1)
        if self.mode >= 5:
            left = z[:, self.left].mean(dim=(1, 2))
            right = z[:, self.right].mean(dim=(1, 2))
            return torch.cat([left, right, left - right], dim=-1)
        return z.mean(dim=(1, 2))

    def forward(self, x):
        return self.head(self.features(x))


def restore_model(saved):
    """Restore a standalone downstream checkpoint, including legacy MI-06 weights."""
    # Older downstream models were always fitted on 200 samples, including topo_v1.
    samples = saved.get('preprocessing', {}).get('preprocess', {}).get('window_samples', 200)
    model = MIClassifier(mode=saved['mode'], checkpoint=saved, scratch=True, window_samples=samples)
    model.load_state_dict(saved['model'], strict=True)
    return model.eval()
