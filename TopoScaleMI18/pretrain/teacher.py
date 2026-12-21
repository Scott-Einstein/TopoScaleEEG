"""EMA target network and token diagnostics."""
import copy
import math
import torch


def initialize(student):
    return copy.deepcopy(student).eval().requires_grad_(False)


@torch.no_grad()
def update(teacher, student, step, total, start, end):
    fraction = step / max(total - 1, 1)
    momentum = start + (end - start) * (1 - math.cos(math.pi * fraction)) / 2
    targets = dict(teacher.named_parameters())
    sources = dict(student.named_parameters())
    if targets.keys() != sources.keys():
        raise ValueError('EMA teacher and student parameter names differ')
    for name, target in targets.items():
        target.lerp_(sources[name], 1.0 - momentum)
    return momentum


@torch.no_grad()
def diagnostics(tokens):
    samples = tokens.float().flatten(0, 2)
    centered = samples - samples.mean(0)
    singular = torch.linalg.svdvals(centered)
    prob = singular / singular.sum().clamp_min(1e-8)
    effective_rank = (-(prob * prob.clamp_min(1e-12).log()).sum()).exp()
    return centered.std(0, unbiased=False).mean().item(), effective_rank.item()
