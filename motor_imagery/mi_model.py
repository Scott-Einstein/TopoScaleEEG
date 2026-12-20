"""V3.1 motor imagery heads for the shared TopoScale encoder. Input is normalized EEG."""
import sys
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pretrain.covariance import targets as covariance_targets
from pretrain.model import Encoder
from pretrain.topology import indices, motor_geometry, validate_coords


TRAIN_MODES = (*range(1, 16), 17)


def load_pretrained(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if 'encoder' not in ckpt or 'motor' not in ckpt.get('domains', {}):
        raise ValueError(f'Expected a motor or mixed pretraining checkpoint: {path}')
    if ckpt.get('sample_rate', 100) != 100:
        raise ValueError('Expected a 100 Hz encoder')
    return ckpt


class TemporalHead(nn.Module):
    def __init__(self, width, fusion):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 1))
        self.norm = nn.LayerNorm(width)
        self.band_norm = nn.LayerNorm(24) if fusion else None
        self.classifier = nn.Sequential(nn.Linear(width + (24 if fusion else 0), 128),
                                        nn.GELU(), nn.Dropout(.3), nn.Linear(128, 2))

    def forward(self, features):
        sequence, power = features
        weights = self.attention(sequence).float().softmax(dim=1)
        pooled = self.norm((sequence.float() * weights).sum(dim=1))
        if self.band_norm is not None:
            pooled = torch.cat((pooled, self.band_norm(power)), dim=-1)
        return self.classifier(pooled)


class FusionHead(nn.Module):
    def __init__(self, width, auxiliary=24):
        super().__init__()
        self.deep_norm = nn.LayerNorm(width)
        self.band_norm = nn.LayerNorm(auxiliary)
        self.classifier = nn.Sequential(nn.Linear(width + auxiliary, 128), nn.GELU(),
                                        nn.Dropout(.3), nn.Linear(128, 2))

    def forward(self, features):
        deep, power = features
        return self.classifier(torch.cat((self.deep_norm(deep), self.band_norm(power)), dim=-1))


class GatedHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Sequential(nn.Linear(2 * width, 64), nn.GELU(), nn.Linear(64, 1), nn.Sigmoid())
        self.classifier = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Dropout(.3), nn.Linear(128, 2))

    def forward(self, features):
        tuned, frozen = (self.norm(branch) for branch in features)
        weight = self.gate(torch.cat((tuned, frozen), dim=-1))
        return self.classifier(weight * tuned + (1 - weight) * frozen)


class MIClassifier(nn.Module):
    """MI-01/03 pooled, MI-02 linear probe, MI-04 channels, MI-05/06 hemispheres."""

    def __init__(self, pretrained_path=None, *, mode=3, checkpoint=None, scratch=False, window_samples=None):
        super().__init__()
        if mode not in TRAIN_MODES:
            raise ValueError('Select MI-01 to MI-15 or MI-17. Use mi_ensemble.py for MI-16.')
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
        if mode in (8, 13):
            self.lap_left = indices(names, ['C3','FC3','CP3','C1','C5'])
            self.lap_right = indices(names, ['C4','FC4','CP4','C2','C6'])
        if mode == 15:
            self.frozen = deepcopy(self.encoder).requires_grad_(False).eval()
        if mode == 17:
            self.region = indices(names, ['FC3', 'FC4', 'C3', 'C4', 'CP3', 'CP4', 'C1', 'C2', 'C5', 'C6'])
        if mode in (6, 11, 13, 14, 15, 17):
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
        elif mode == 12:
            self.encoder.requires_grad_(False)
            self.head = nn.Linear(3 * dim, 2)
        elif mode == 7:
            self.head = nn.Sequential(nn.LayerNorm(9 * dim), nn.Linear(9 * dim, 128),
                                      nn.GELU(), nn.Dropout(.3), nn.Linear(128, 2))
        elif mode == 15:
            self.head = GatedHead(3 * dim)
        elif mode == 17:
            self.head = FusionHead(3 * dim, auxiliary=165)
        elif mode == 8:
            self.head = FusionHead(3 * dim)
        elif mode in (9, 13):
            self.head = TemporalHead(3 * dim, fusion=mode == 13)
        elif mode == 4:
            self.head = nn.Sequential(
                nn.Linear(64 * dim, 256), nn.GELU(), nn.Dropout(.5), nn.Linear(256, 2))
        elif mode >= 5:
            self.head = nn.Sequential(
                nn.LayerNorm(3 * dim), nn.Linear(3 * dim, 128),
                nn.GELU(), nn.Dropout(.3), nn.Linear(128, 2))
        else:
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(.3), nn.Linear(dim, 2))

    def train(self, mode=True):
        super().train(mode)
        if self.mode == 15:
            self.frozen.eval()
        return self

    def use_shared_channels(self, shared):
        """Adapt a restored model to the common EEGMMIDB/OpenBMI electrodes."""
        if self.mode >= 5:
            if not set(self.left + self.right).issubset(shared):
                raise ValueError('OpenBMI is missing a required motor electrode')
            self.left = [shared.index(i) for i in self.left]
            self.right = [shared.index(i) for i in self.right]
        if self.mode in (8, 13):
            if not set(self.lap_left + self.lap_right).issubset(shared):
                raise ValueError('Missing C3/C4 Laplacian neighbors. Check C1/C2/C5/C6 and FC/CP3/4.')
            self.lap_left = [shared.index(position) for position in self.lap_left]
            self.lap_right = [shared.index(position) for position in self.lap_right]
        if self.mode == 17:
            if not set(self.region).issubset(shared):
                raise ValueError('Missing MI-17 motor electrodes in the shared montage')
            self.region = [shared.index(position) for position in self.region]
        if self.coords is not None:
            self.coords = self.coords[shared]
        if self.mode == 4:
            self.shared = torch.tensor(shared, device=next(self.parameters()).device)

    def band_features(self, signal):
        """Central two seconds, six bands, four features per band at 100 Hz."""
        with torch.autocast(device_type=signal.device.type, enabled=False):
            begin = max(0, (signal.shape[-1] - 200) // 2)
            signal = signal[..., begin:begin+200].float()
            if signal.size(-1) != 200:
                raise ValueError('Laplacian features need at least 200 samples')
            def lateral_power(group):
                local = signal[:, group[0]] - signal[:, group[1:]].mean(dim=1)
                window = torch.hann_window(200, device=signal.device)
                tapered = local * window
                spectrum = torch.fft.rfft(tapered).abs().square() * (2 / (200 * window.square().sum()))
                bounds = ((16,20),(20,26),(26,36),(36,48),(48,61),(16,61))
                return torch.stack([spectrum[:, lo:hi].sum(-1) for lo,hi in bounds], dim=-1)
            left = lateral_power(self.lap_left)
            right = lateral_power(self.lap_right)
            log_left = (left + 1e-8).log()
            log_right = (right + 1e-8).log()
            return torch.cat((log_left, log_right, log_left-log_right,
                              (left-right)/(left+right+1e-8)), dim=-1)

    @torch.no_grad()
    def cov_features(self, signal):
        with torch.autocast(device_type=signal.device.type, enabled=False):
            covariance = covariance_targets(signal[:, self.region].float())
            identity = torch.eye(10, device=signal.device, dtype=torch.float32)
            eigenvalues, vectors = torch.linalg.eigh(.95 * covariance + .005 * identity)
            log_values = eigenvalues.clamp_min(1e-6).log()
            log_cov = (vectors * log_values.unsqueeze(-2)) @ vectors.transpose(-2, -1)
            row, column = torch.triu_indices(10, 10, device=signal.device)
            scale = torch.where(row == column, 1., 2. ** .5)
            return (log_cov[:, :, row, column] * scale).flatten(1)

    def pool_roi(self, tokens):
        left = tokens[:, self.left].mean(dim=(1, 2))
        right = tokens[:, self.right].mean(dim=(1, 2))
        return torch.cat([left, right, left - right], dim=-1)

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
        if self.mode == 7:
            def statistics(region):
                values = z[:, region].float()
                variance = values.var(dim=2, unbiased=False)
                return torch.cat((values.mean((1,2)), (variance+1e-6).sqrt().mean(1),
                                  (variance+1e-6).log().mean(1)), dim=-1)
            left, right = statistics(self.left), statistics(self.right)
            return torch.cat((left, right, left-right), dim=-1)
        if self.mode in (9, 13):
            left, right = z[:, self.left].mean(1), z[:, self.right].mean(1)
            sequence = torch.cat((left, right, left-right), dim=-1)
            return sequence, self.band_features(x) if self.mode == 13 else None
        if self.mode >= 5:
            pooled = self.pool_roi(z)
            if self.mode == 15:
                with torch.no_grad():
                    reference = self.pool_roi(self.frozen(x, coords=self.coords))
                return pooled, reference
            if self.mode == 17:
                return pooled, self.cov_features(x)
            return (pooled, self.band_features(x)) if self.mode == 8 else pooled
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
