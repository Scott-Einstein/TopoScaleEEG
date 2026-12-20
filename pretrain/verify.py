"""Checkpoint inspection and downstream input adapter for motor and mixed pretraining."""
import sys
import torch
from torch import nn
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pretrain.model import Encoder
from pretrain.topology import indices, validate_coords
from pretrain.objectives import normalize_window


def filter_continuous(x_uv, stats):
    """Apply to a continuous 100 Hz NumPy array [C,T] BEFORE extracting trials."""
    from scipy.signal import butter, sosfiltfilt
    import numpy as np
    band = stats.get("band_hz")
    if not band:
        return np.ascontiguousarray(x_uv, dtype=np.float32)
    sos = butter(4, band, btype="bandpass", fs=100, output="sos")
    return np.ascontiguousarray(sosfiltfilt(sos, x_uv, axis=-1), dtype=np.float32)


def prepare_window(x_uv, stats):
    """Input already resampled and filtered. Apply reference, centering and scaling."""
    x = x_uv.float()
    if stats.get("car", False):
        x = x - x.mean(dim=1, keepdim=True)
    return normalize_window(x, stats)




def load_encoder(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    encoder = Encoder(**ck['model_args'])
    encoder.load_state_dict(ck['encoder'], strict=True)
    return encoder.eval(), ck


def get_coords(ck, domain):
    stats = ck['domains'][domain]
    coords = stats.get('coords', ck.get('coords') if domain == 'motor' else None)
    if coords is not None:
        if domain != 'motor':
            raise ValueError('Unexpected coordinates for bipolar sleep')
        validate_coords(stats['channels'], coords)
    return coords


def features(encoder, checkpoint, x_uv, domain, channel_names=None):
    stats = checkpoint['domains'][domain]
    names = stats['channels']
    if x_uv.ndim != 3 or x_uv.size(1) != len(names):
        raise ValueError('Expected [B,C,T] with complete channel set')
    if channel_names is not None:
        if len(channel_names) != len(names):
            raise ValueError('Expected one name per channel')
        x_uv = x_uv[:, indices(channel_names, names)]
    xyz = get_coords(checkpoint, domain)
    if xyz is not None:
        xyz = xyz.to(x_uv.device)
    return encoder(prepare_window(x_uv, stats), coords=xyz, domain=domain)


class MotorEncoder(nn.Module):
    """For a fixed list of EEGMMIDB channels. Expects 100 Hz filtered microvolts by default."""
    def __init__(self, path, channel_names, normalized=False):
        super().__init__()
        self.encoder, ck = load_encoder(path)
        stats = ck['domains']['motor']
        self.channels = stats['channels']
        self.band_hz = stats.get('band_hz')
        self.center = stats['median_uV']
        self.scale = stats['iqr_uV']
        self.normalized = normalized
        self.window_samples = stats.get('window_samples', 400)
        self.preprocessing = {k:stats[k] for k in ('car','demean','median_uV','iqr_uV','band_hz') if k in stats}
        order = indices(channel_names, self.channels)
        if len(channel_names) != len(order):
            raise ValueError('Expected exactly the motor checkpoint channels')
        self.register_buffer('order', torch.tensor(order), persistent=False)
        self.register_buffer('coords', get_coords(ck, 'motor'))

    def forward(self, x):
        if x.ndim != 3 or x.size(1) != len(self.channels):
            raise ValueError('Input must match channel_names')
        x = x.index_select(1, self.order).float()
        if not self.normalized:
            x = prepare_window(x, self.preprocessing)
        return self.encoder(x, coords=self.coords)

    def lateral_features(self, x):
        z = self(x).mean(dim=2)
        left = z[:, indices(self.channels, ['FC3', 'C3', 'CP3'])].mean(dim=1)
        right = z[:, indices(self.channels, ['FC4', 'C4', 'CP4'])].mean(dim=1)
        return torch.cat([left, right, left - right], dim=-1)


@torch.no_grad()
def verify(path):
    torch.manual_seed(42)
    enc, ck = load_encoder(path)
    print('epoch', ck['epoch'], 'score', ck['score'])
    stats = ck['domains']['motor']
    names = stats['channels']
    xyz = get_coords(ck, 'motor')
    print('motor geometry:', stats.get('coord_source', 'legacy'), 'band:', stats.get('band_hz'))
    norms = [float(block.distance_weight.norm()) for block in enc.blocks]
    print('distance norms', norms)
    if xyz is not None and not all(v > 0 for v in norms):
        raise ValueError('Topology enabled but a distance layer has zero or invalid weights')
    print('preprocessing', {key:stats.get(key) for key in ('car','demean','window_samples','iqr_uV')})
    for domain, info in ck['domains'].items():
        count = len(info['channels'])
        samples = info.get('window_samples', 400)
        x = torch.randn(1, count, samples) * ck['domains'][domain]['iqr_uV']
        z = features(enc, ck, x, domain)
        assert z.shape == (1, count, samples // 50, enc.dim) and torch.isfinite(z).all()
        print(domain, tuple(z.shape))
    x = torch.randn(2, len(names), stats.get('window_samples', 400)) * stats['iqr_uV']
    adapter = MotorEncoder(path, names).eval()
    i, j = indices(names, ['C3', 'C4'])
    swapped = x.clone()
    swapped[:, [i, j]] = x[:, [j, i]]
    base = adapter(x)
    torch.testing.assert_close(base, features(enc,ck,x,'motor'))
    assert adapter.lateral_features(x).shape == (2, 3 * enc.dim)
    other = adapter(swapped)
    delta = (base.mean((1, 2)) - other.mean((1, 2))).abs().max().item()
    print('C3/C4 swap, pooled max difference:', delta)
    reordered = MotorEncoder(path, names[::-1]).eval()
    torch.testing.assert_close(base, reordered(x.flip(1)), rtol=1e-5, atol=1e-6)
    print('Channel name realignment passed')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    verify(parser.parse_args().checkpoint)
