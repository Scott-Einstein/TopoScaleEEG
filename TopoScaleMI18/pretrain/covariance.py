"""Trace-normalized motor covariance in three frequency bands."""
import torch
from torch.nn import functional as F
from pretrain.objectives import BANDS


def targets(signal):
    size = signal.shape[-1]
    bins = torch.fft.rfftfreq(size, d=.01, device=signal.device)
    spectrum = torch.fft.rfft(signal.float())
    matrices = []
    for low, high in BANDS:
        keep = (bins >= low) & ((bins <= high) if high == 30 else (bins < high))
        filtered = torch.fft.irfft(spectrum * keep, n=size)
        covariance = filtered @ filtered.transpose(1, 2)
        trace = covariance.diagonal(dim1=1, dim2=2).sum(-1)
        matrices.append(covariance / trace[:, None, None].clamp_min(1e-8))
    return torch.stack(matrices, dim=1)


def loss(signal, tokens, mask, region, head):
    selected = tokens.index_select(1, region).mean(2)
    prediction = head(selected.flatten(1)).reshape(signal.size(0), 3, 55)
    truth = targets(signal.index_select(1, region))
    row, col = torch.triu_indices(10, 10, device=signal.device)
    active = mask.index_select(1, region).any(-1)
    weight = (active[:, row] | active[:, col]).unsqueeze(1)
    error = F.smooth_l1_loss(prediction, 10. * truth[:, :, row, col], reduction='none')
    return (weight * error).sum() / (3 * weight.sum().clamp_min(1))
