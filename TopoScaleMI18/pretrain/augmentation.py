"""Independent views with aligned time indices and fixed electrode identities."""
import torch
from pretrain.objectives import make_mask


def sample_mask(signal, domain, options, distances, generator):
    batch, channels, length = signal.shape
    blocks = length // 50
    if domain == 'sleep' and options.sleep_mask:
        hidden = blocks // 4
        starts = torch.randint(blocks-hidden+1, (batch, channels, 1), generator=generator)
        synchronous = torch.rand(batch, 1, 1, generator=generator) < .30
        starts = torch.where(synchronous, starts[:, :1], starts)
        offsets = torch.arange(blocks) - starts
        mask = (offsets >= 0) & (offsets < hidden)
    else:
        method = options.mask
        if domain == 'sleep' and method == 'region':
            method = 'independent'
        mask = make_mask(batch, channels, blocks, generator, method, distances)
    return mask.to(signal.device)


def augment(signal, domain, generator):
    batch, channels, length = signal.shape
    def draw(width=1):
        return torch.rand(batch, width, 1, generator=generator, device=signal.device)
    view = signal * torch.where(draw() < .5, .8 + .4 * draw(), 1.)
    view = view * torch.where(draw() < .3, .9 + .2 * draw(channels), 1.)
    snr = 20 + 15 * draw()
    sigma = view.square().mean((1, 2), keepdim=True).sqrt() * 10 ** (-snr / 20)
    noise = torch.randn(view.shape, device=view.device, generator=generator)
    view = view + (draw() < .3) * sigma * noise
    visible = torch.ones(batch, channels, 1, device=view.device, dtype=torch.bool)
    if domain == 'motor':
        rate = (.05 + .10 * draw()) * (draw() < .3)
        visible = draw(channels) >= rate
    return view.masked_fill(~visible, 0.), visible.squeeze(-1)
