"""TopoScale-EEG encoder for 100 Hz EEG. All time lengths are multiples of 50."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class AxialBlock(nn.Module):
    def __init__(self, d, heads, symmetry=False):
        super().__init__()
        self.time = nn.MultiheadAttention(d, heads, batch_first=True)
        self.space = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(3))
        self.ff = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
        self.distance_weight = nn.Parameter(torch.zeros(heads))

        self.mirror_weight = nn.Parameter(torch.zeros(heads)) if symmetry else None

    def forward(self, x, distances, mirror=None):
        b, c, n, d = x.shape
        t = self.norm[0](x).reshape(b*c, n, d)
        x = x + self.time(t, t, t, need_weights=False)[0].reshape(b, c, n, d)
        s = self.norm[1](x).transpose(1, 2).reshape(b*n, c, d)
        bias = None
        if distances is not None:
            bias = self.distance_weight[:, None, None] * distances
            if self.mirror_weight is not None:
                bias = bias + self.mirror_weight[:, None, None] * mirror
            bias = bias.repeat(b*n, 1, 1)
        z = self.space(s, s, s, attn_mask=bias, need_weights=False)[0]
        x = x + z.reshape(b, n, c, d).transpose(1, 2)
        return x + self.ff(self.norm[2](x))


def branch(size, width):
    return nn.Sequential(nn.Conv1d(2, width, 7, stride=2, padding=3),
                         nn.GELU(), nn.AdaptiveAvgPool1d(5), nn.Flatten(),
                         nn.Linear(width*5, size))


class Encoder(nn.Module):
    def __init__(self, dim=128, depth=4, heads=4, single=False, spectral=False, symmetry=False, adapter_dim=0):
        super().__init__()
        self.dim = dim
        self.local = branch(dim if single else dim//2, 32 if single else 16)
        self.context = None if single else branch(dim//2, 16)
        self.xyz = nn.Linear(3, dim, bias=False)
        self.blocks = nn.ModuleList(AxialBlock(dim, heads, symmetry) for _ in range(depth))
        self.output = nn.LayerNorm(dim)
        self.symmetry = symmetry
        self.spectral = (nn.Sequential(nn.Linear(41, 32), nn.GELU(), nn.Linear(32, dim))
                         if spectral else None)

        self.adapters = nn.ModuleDict()
        if adapter_dim:
            for domain in ('motor', 'sleep'):
                self.adapters[domain] = nn.Sequential(
                    nn.LayerNorm(dim), nn.Linear(dim, adapter_dim), nn.GELU(), nn.Linear(adapter_dim, dim))

    def forward(self, x, masked=None, coords=None, domain='motor', targets=False):
        """x is normalized [batch, channel, time]. Returns [B,C,T/50,dim].
        coords is [C,3] in head coordinates (metres); use NaN for unknown electrodes.
        Pass only real channels in a batch; use separate batches for distinct layouts.
        """
        b, c, t = x.shape
        if t % 50 or t == 0:
            raise ValueError("time length must be a positive multiple of 50")
        n = t//50
        if masked is None:
            masked = torch.zeros((b,c,n), dtype=torch.bool, device=x.device)
        hide = masked.repeat_interleave(50, dim=-1)
        # Mask BEFORE extracting any context. Padding and hidden samples are unobserved.
        seq = torch.stack((x.masked_fill(hide, 0), (~hide).to(x.dtype)), dim=2)
        def patches(signal, length):
            return signal.unfold(-1, length, 50).transpose(2, 3).reshape(-1, 2, length)
        z = self.local(patches(seq, 50))
        if self.context is not None or self.spectral is not None:
            ctx = patches(F.pad(seq, (25, 25)), 100)
        if self.context is not None:
            z = torch.cat((z, self.context(ctx)), dim=-1)
        if self.spectral is not None:
            # Compute FFT only from the already masked 1 s context. Never read clean x.
            taper = torch.hann_window(100, device=x.device)
            power = torch.fft.rfft(ctx[:, 0].float() * taper).abs().square()
            visible = ctx[:, 1].mean(-1, keepdim=True)
            freq = torch.cat([torch.log1p(power[:, 1:41]), visible], -1)
            z = z + self.spectral(freq) * visible
        z = z.reshape(b,c,n,self.dim)
        phase = torch.arange(n, device=x.device)[:,None] * torch.exp(
            torch.arange(0,self.dim,2,device=x.device)*(-math.log(10000)/self.dim))
        z = z + torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        if self.adapters:
            z = z + 0.1 * self.adapters[domain](z)
        distances = mirror = None
        if coords is not None:
            known = coords.isfinite().all(-1)
            pos = torch.where(known[:,None], coords, 0.) / 0.1
            z = z + self.xyz(pos)[None,:,None,:]
            distances = torch.cdist(pos,pos) * (known[:,None] & known[None,:])
            if self.symmetry:
                # Reflect across the sagittal plane. 0.2 corresponds to a 2 cm width.
                reflected = pos * pos.new_tensor([-1., 1., 1.])
                opposite = pos[:, 0, None] * pos[None, :, 0] < 0
                mirror = torch.exp(-0.5 * (torch.cdist(reflected, pos) / 0.2).square()) * opposite
        states = []
        for index, block in enumerate(self.blocks):
            z = block(z, distances, mirror)
            if targets and index >= len(self.blocks) - 2:
                states.append(F.layer_norm(z.float(), (self.dim,)))
        return torch.stack(states).mean(0) if targets else self.output(z)
