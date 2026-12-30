"""Training seeds, checkpoint writes and backbone loading."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def parse_layers(value):
    layers = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not layers:
        raise argparse.ArgumentTypeError("At least one injection layer is required")
    return layers


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_frozen_stable_audio(args, device):
    from stable_audio_tools.models.factory import create_model_from_config
    from stable_audio_tools.models.utils import load_ckpt_state_dict

    with open(args.model_config, "r", encoding="utf-8") as handle:
        model_config = json.load(handle)
    full_model = create_model_from_config(model_config)
    full_model.load_state_dict(load_ckpt_state_dict(args.checkpoint))
    full_model.eval().requires_grad_(False)

    with torch.inference_mode():
        start = full_model.conditioner.conditioners["seconds_start"]([0.0], "cpu")[0].detach()
        total = full_model.conditioner.conditioners["seconds_total"]([float(args.seconds)], "cpu")[0].detach()

    diffusion_transformer = full_model.model.model
    full_model.model.model = None
    full_model.pretransform = None
    full_model.conditioner = None
    del full_model

    if device.type == "cuda":
        backbone_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
        diffusion_transformer = diffusion_transformer.to(device=device, dtype=backbone_dtype)
    else:
        diffusion_transformer = diffusion_transformer.to(device=device, dtype=torch.float32)
    diffusion_transformer.eval().requires_grad_(False)
    return diffusion_transformer, start, total, model_config
