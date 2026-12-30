"""Generate one clip with Stable Audio Open and the EDSA adapter."""

import json

import torch

from modules.edsa.sampling import EDSASamplingWrapper


NOISE_SCHEDULE = {"sigma_min": 0.03, "sigma_max": 1000, "rho": 1.0}


def generate_audio(args, prompt, attributes, output_path):
    import torchaudio
    from einops import rearrange

    from edsa_control_adapter import EDSAControlModel
    from stable_audio_tools.inference.generation import generate_diffusion_cond
    from stable_audio_tools.models.factory import create_model_from_config
    from stable_audio_tools.models.utils import load_ckpt_state_dict

    if not torch.cuda.is_available():
        raise RuntimeError("Stable Audio and EDSA generation require a CUDA GPU")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must be a CUDA device for audio generation")

    with open(args.stable_config, encoding="utf-8") as handle:
        stable_config = json.load(handle)
    edsa_checkpoint = torch.load(args.edsa, map_location="cpu", weights_only=False)
    control_config = edsa_checkpoint["control_config"]
    expected_names = ["global_brightness", "global_perceptual_activity"]
    if control_config.get("attribute_names") != expected_names:
        raise RuntimeError(
            f"EDSA attribute order mismatch: {control_config.get('attribute_names')}"
        )

    model = create_model_from_config(stable_config)
    model.load_state_dict(load_ckpt_state_dict(args.stable_checkpoint))
    model = model.to(device).eval().half().requires_grad_(False)
    controller = EDSAControlModel(
        model.model.model,
        control_config["attribute_mean"],
        control_config["attribute_std"],
        injection_layers=control_config["injection_layers"],
        adapter_dim=control_config["adapter_dim"],
        dropout=control_config["dropout"],
        activity_center_residual=control_config.get(
            "activity_center_strength",
            control_config.get("activity_center_residual", False),
        ),
    )
    controller.load_control_state_dict(edsa_checkpoint["control_state_dict"], strict=True)
    controller = controller.to(device=device).eval()
    control_pair = torch.tensor(
        [[attributes["global_brightness"], attributes["global_perceptual_activity"]]],
        device=device,
        dtype=torch.float16,
    )
    sampling_wrapper = EDSASamplingWrapper(
        controller, control_pair, strength=args.control_strength
    )
    model.model.model = sampling_wrapper

    sample_rate = int(stable_config["sample_rate"])
    sample_size = sample_rate * args.seconds
    conditioning = [{
        "prompt": prompt,
        "seconds_start": 0,
        "seconds_total": args.seconds,
    }]
    with torch.inference_mode():
        audio = generate_diffusion_cond(
            model=model,
            steps=args.steps,
            cfg_scale=args.cfg_scale,
            conditioning=conditioning,
            negative_conditioning=None,
            batch_size=1,
            sample_size=sample_size,
            seed=args.seed,
            device=device,
            sampler_type=args.sampler,
            **NOISE_SCHEDULE,
        )
    audio = audio[:, :, :sample_size]
    audio = rearrange(audio, "b d n -> d (b n)").float().cpu()
    if audio.shape[-1] < sample_size:
        audio = torch.nn.functional.pad(audio, (0, sample_size - audio.shape[-1]))
    if not bool(torch.isfinite(audio).all()):
        raise RuntimeError("generated audio contains NaN or Inf")
    peak = float(audio.abs().max())
    gain = min(1.0, 0.99 / max(peak, 1e-8))
    saved_audio = (audio[:, :sample_size] * gain).clamp(-1.0, 1.0)
    torchaudio.save(
        str(output_path), saved_audio, sample_rate, encoding="PCM_F", bits_per_sample=32
    )
    return {
        **NOISE_SCHEDULE,
        "sample_rate": sample_rate,
        "samples": sample_size,
        "peak_before_attenuation": peak,
        "attenuation_gain": gain,
        "normalization_policy": "attenuate only when clipping is possible; never amplify",
        "edsa_epoch": int(edsa_checkpoint["epoch"]),
        "injection_layers": list(control_config["injection_layers"]),
    }
