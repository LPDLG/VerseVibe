"""Prepare time and text conditioning and sample diffusion noise."""

import math

import torch


def make_conditioning(batch_size, prompt, prompt_mask, start, total, device):
    dtype = prompt.dtype
    start = start.to(device=device, dtype=dtype).expand(batch_size, -1, -1)
    total = total.to(device=device, dtype=dtype).expand(batch_size, -1, -1)
    cross = torch.cat([prompt, start, total], dim=1)
    ones = torch.ones(batch_size, 1, device=device, dtype=torch.bool)
    cross_mask = torch.cat([prompt_mask, ones, ones], dim=1)
    global_embed = torch.cat([start.squeeze(1), total.squeeze(1)], dim=-1)
    return cross, cross_mask, global_embed


def noise_batch(latent, generator=None):
    batch = latent.shape[0]
    timesteps = torch.rand(batch, device=latent.device, generator=generator)
    alpha = torch.cos(timesteps * math.pi / 2)[:, None, None]
    sigma = torch.sin(timesteps * math.pi / 2)[:, None, None]
    noise = torch.randn(latent.shape, device=latent.device, dtype=latent.dtype, generator=generator)
    noisy = latent * alpha + noise * sigma
    target = noise * alpha - latent * sigma
    return noisy, timesteps, target
