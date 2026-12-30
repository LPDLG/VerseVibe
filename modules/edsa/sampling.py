"""Attach control attributes to each diffusion step."""

import torch
from torch import nn


class EDSASamplingWrapper(nn.Module):
    """Supply fixed attributes while Stable Audio drives the diffusion timesteps."""

    def __init__(self, controller, attributes, strength=1.0):
        super().__init__()
        self.controller = controller
        self.register_buffer("attributes", attributes)
        self.strength = float(strength)

    def set_control(self, attributes, strength):
        if tuple(attributes.shape) != (1, 2):
            raise ValueError(f"expected one [brightness,activity] pair, got {tuple(attributes.shape)}")
        self.attributes.copy_(attributes.to(device=self.attributes.device, dtype=self.attributes.dtype))
        self.strength = float(strength)

    def forward(self, x, timesteps, *args, **kwargs):
        attributes = self.attributes
        if x.shape[0] != attributes.shape[0]:
            if attributes.shape[0] != 1:
                raise ValueError("only a singleton control pair can be expanded during sampling")
            attributes = attributes.expand(x.shape[0], -1)
        keep = torch.ones(attributes.shape[0], device=x.device)
        with self.controller.use_control(
            attributes,
            timesteps,
            keep_mask=keep,
            latent_length=x.shape[-1],
            strength=self.strength,
        ):
            return self.controller.diffusion_transformer(x, timesteps, *args, **kwargs)
