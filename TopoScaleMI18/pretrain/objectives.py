"""Masked waveform, local spectral and bilateral MI objectives at 100 Hz."""
import torch
from torch import nn
from torch.nn import functional as F
from pretrain.topology import indices

BANDS = ((8, 13), (13, 20), (20, 30))
PAIRS = (("FC3", "FC4"), ("C3", "C4"), ("CP3", "CP4"), ("C1", "C2"), ("C5", "C6"))
METRICS = ("loss", "wave", "spec", "baseline", "band", "asym", "latent", "cons", "cov", "sleep_band", "reconstruction")
MASKS = ("independent", "temporal", "channel", "region")


def normalize_window(x, stats):
    """Input in microvolts, already filtered if band_hz is set. x: [B,C,T]."""
    if stats.get("demean", False):
        x = x - x.mean(-1, keepdim=True)
    center = 0.0 if stats.get("demean", False) else stats["median_uV"]
    return (x - center) / stats["iqr_uV"]


def make_mask(batch, channels, n, generator, mode="mixed", distances=None):
    """CPU generator. Hide exactly half the channel-time tokens in each sample."""
    if n < 4 or n % 2 or channels % 2:
        raise ValueError("Expected even channel count and even patch count >= 4")
    if mode == "region" and distances is None:
        raise ValueError("Region masks require motor electrode coordinates")
    if mode not in (*MASKS, "mixed"):
        raise ValueError(mode)
    choices = MASKS if distances is not None else MASKS[:-1]
    half = n // 2
    starts = torch.randint(half + 1, (batch, channels, 1), generator=generator)
    offsets = torch.arange(n) - starts
    mask = (offsets >= 0) & (offsets < half)
    if mode == "independent":
        return mask
    for i in range(batch):
        kind = mode
        if kind == "mixed":
            kind = choices[torch.randint(len(choices), (), generator=generator).item()]
        if kind == "temporal":
            mask[i] = mask[i, :1].expand(channels, n).clone()
        elif kind == "channel":
            order = torch.randperm(channels, generator=generator)
            mask[i] = False
            mask[i, order[:channels // 2]] = True
        elif kind == "region":
            # Nearby electrodes share a span. The complement hides the opposite half.
            anchor = torch.randint(channels, (), generator=generator).item()
            near = distances[anchor].argsort()[:channels // 2]
            first = bool(torch.randint(2, (), generator=generator).item())
            mask[i, :, :half] = first
            mask[i, :, half:] = not first
            mask[i, near, :half] = not first
            mask[i, near, half:] = first
    return mask


def log_bandpower(frames):
    """1 s Hann periodogram. Bins [8,13), [13,20), [20,30] Hz."""
    if frames.size(-1) != 100:
        raise ValueError("Expected one second at 100 Hz")
    w = torch.hann_window(100, device=frames.device)
    power = torch.fft.rfft((frames - frames.mean(-1, keepdim=True)) * w).abs().square()
    power = power * (2.0 / (100 * w.square().sum()))
    bands = [power[..., lo:hi + int(hi == 30)].sum(-1) for lo, hi in BANDS]
    return torch.stack(bands, -1).clamp_min(1e-8).log()


class PredictionHeads(nn.Module):
    def __init__(self, dim, use_band=True, use_asym=True):
        super().__init__()
        self.wave = nn.Linear(dim, 50)
        self.band = nn.Linear(dim, len(BANDS)) if use_band else None
        self.asym = nn.Linear(dim, len(BANDS), bias=False) if use_asym else None


def reconstruction_terms(x, z, mask, heads, pairs, legacy=False):
    """x is the reconstruction target. Only the encoder receives masked input."""
    pred = heads.wave(z)
    target = x.unfold(-1, 50, 50)
    wave = F.l1_loss(pred[mask], target[mask])
    baseline = target[mask].abs().mean()
    # Sliding 1 s windows. No power target includes a visible patch of that channel.
    full = mask[..., :-1] & mask[..., 1:]
    frames = x.unfold(-1, 100, 50)
    if legacy:
        # Historical objective with one contiguous half-window per channel.
        width = x.shape[-1] // 2
        p, y = pred[mask].reshape(-1, width), target[mask].reshape(-1, width)
    else:
        width = 100
        p = pred.flatten(-2).unfold(-1, width, 50)[full]
        y = frames[full]
    taper = torch.hann_window(width, device=x.device)

    def spectrum(signal):
        return torch.log1p(torch.fft.rfft(signal * taper).abs().square())

    spec = F.l1_loss(spectrum(p), spectrum(y))
    band = asym = x.new_zeros(())
    if pairs is not None and (heads.band is not None or heads.asym is not None):
        powers = log_bandpower(frames)
        features = (z[..., :-1, :] + z[..., 1:, :]) * 0.5
        if heads.band is not None:
            band = F.smooth_l1_loss(heads.band(features[full]), powers[full])
        if heads.asym is not None:
            left, right = pairs
            active = full[:, left] | full[:, right]
            # At least one side must be fully hidden throughout the 1 s frame.
            estimate = heads.asym(features[:, left] - features[:, right])
            truth = powers[:, left] - powers[:, right]
            error = F.smooth_l1_loss(estimate, truth, reduction="none").mean(-1)
            asym = (error * active).sum() / active.sum().clamp_min(1)
    return wave, spec, baseline, band, asym


def pair_indices(channels, device):
    return tuple(torch.tensor(indices(channels, names), device=device) for names in zip(*PAIRS))


class MultiTaskHeads(PredictionHeads):
    def __init__(self, dim, options):
        super().__init__(dim, options.band_weight > 0, options.asym_weight > 0)
        def projection(width):
            return nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, dim))
        if options.latent_weight:
            self.latent = projection(dim)
        if options.cons_weight:
            self.cons = projection(dim)
        if options.cov_weight:
            self.cov = nn.Sequential(nn.Linear(dim * 10, 256), nn.GELU(), nn.Linear(256, 165))
        if options.sleep_weight:
            self.sleep = nn.Linear(dim, 5)


def sleep_targets(signal):
    size = signal.size(-1)
    window = torch.hann_window(size, device=signal.device)
    bins = torch.fft.rfftfreq(size, .01, device=signal.device)
    spectrum = torch.fft.rfft(window * signal.float()).abs().square() * (2 / (size * window.square().sum()))
    ranges = ((.5,4), (4,8), (8,12), (12,16), (16,30))
    return torch.stack([spectrum[..., (bins >= low) & (bins < high)].sum(-1)
                        for low, high in ranges], dim=-1).clamp_min(1e-8).log()


def compute(signal, tokens, mask, heads, pairs, options, target, visible):
    from pretrain.covariance import loss as covariance_loss
    wave, spec, baseline, band, asym = reconstruction_terms(signal, tokens, mask, heads, pairs, options.legacy)
    latent = consistency = covariance = sleep = tokens.new_zeros(())
    if options.latent_weight:
        latent = 1 - F.cosine_similarity(heads.latent(tokens[mask]), target[mask], dim=-1).mean()
    if options.cons_weight:
        active = visible & (~mask).any(-1)
        student = heads.cons(tokens.mean(dim=2))
        error = 1 - F.cosine_similarity(student, target.mean(dim=2), dim=-1)
        consistency = (error * active).sum() / active.sum().clamp_min(1)
    if pairs is not None and options.cov_weight:
        region = torch.stack(pairs, dim=1).flatten()
        covariance = covariance_loss(signal, tokens, mask, region, heads.cov)
    if pairs is None and options.sleep_weight:
        sleep = F.smooth_l1_loss(heads.sleep(tokens.mean(2)), sleep_targets(signal))
    reconstruction = wave + options.spec_weight * spec
    loss = (options.wave_weight * wave + options.spec_weight * spec + options.band_weight * band
            + options.asym_weight * asym + options.latent_weight * latent + options.cons_weight * consistency
            + options.cov_weight * covariance + options.sleep_weight * sleep)
    values = torch.stack([loss, wave, spec, baseline, band, asym, latent, consistency, covariance,
                          sleep, reconstruction]).detach()
    if not torch.isfinite(values).all():
        raise FloatingPointError('Nonfinite self-supervised objective')
    return loss, values


def masked_losses(x, z, mask, heads, pairs, weights, legacy=False):
    wave, spec, baseline, band, asym = reconstruction_terms(x, z, mask, heads, pairs, legacy)
    loss = wave + weights[0]*spec + weights[1]*band + weights[2]*asym
    return loss, torch.stack([loss, wave, spec, baseline, band, asym]).detach().cpu().numpy()
