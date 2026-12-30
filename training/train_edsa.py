"""Train EDSA adapters on a frozen Stable Audio Open 1.0 backbone."""

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from modules.edsa.conditioning import make_conditioning, noise_batch
from modules.edsa.losses import contrastive_metrics, make_attribute_negative, per_sample_mse
from training.cache import GTRACachedDataset, describe_dataset
from training.utils import atomic_torch_save, load_frozen_stable_audio, parse_layers, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CONTROL_DIR = DATA_DIR / "edsa_control_data_v1"
DEFAULT_REPO = PROJECT_ROOT / "third_party" / "stable-audio"


def build_checkpoint(controller, args, epoch, best_objective, history, optimizer=None, scaler=None):
    payload = {
        "format_version": 2,
        "method": "emotion_decoupled_stage_aware_control_adapter",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "epoch": int(epoch),
        "best_val_objective": float(best_objective),
        "control_config": controller.get_config(),
        "control_state_dict": controller.control_state_dict(),
        "training_args": vars(args),
        "history": history,
        "test_set_used": False,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    return payload


def predict(controller, noisy, timesteps, attributes, cross, global_embed, cross_mask, keep, amp_dtype, device):
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
        return controller(
            noisy,
            timesteps,
            attributes,
            cross,
            global_embed,
            cross_attn_mask=cross_mask,
            control_keep_mask=keep,
            use_checkpointing=False,
        )


@torch.no_grad()
def validate(controller, loader, start_embed, total_embed, device, amp_dtype, args):
    controller.eval()
    denoise_values = []
    brightness_hinges = []
    activity_hinges = []
    brightness_directions = []
    activity_directions = []
    brightness_margins = []
    activity_margins = []
    generator = torch.Generator(device=device).manual_seed(args.seed + 10000)
    for batch_index, batch in enumerate(loader):
        if args.max_val_batches and batch_index >= args.max_val_batches:
            break
        latent = batch["latent"].to(device, non_blocking=True)
        attributes = batch["attributes"].to(device, non_blocking=True)
        prompt = batch["prompt_embedding"].to(device, non_blocking=True)
        prompt_mask = batch["prompt_mask"].to(device, non_blocking=True)
        cross, cross_mask, global_embed = make_conditioning(
            len(latent), prompt, prompt_mask, start_embed, total_embed, device
        )
        noisy, timesteps, target = noise_batch(latent, generator=generator)
        keep = torch.ones(len(latent), device=device)
        correct = predict(
            controller, noisy, timesteps, attributes, cross, global_embed, cross_mask,
            keep, amp_dtype, device
        )
        correct_errors = per_sample_mse(correct, target)
        denoise_values.extend(correct_errors.cpu().tolist())
        for attribute_index, hinges, directions, margins in (
            (0, brightness_hinges, brightness_directions, brightness_margins),
            (1, activity_hinges, activity_directions, activity_margins),
        ):
            negative = make_attribute_negative(attributes, attribute_index)
            if negative is None:
                continue
            wrong = predict(
                controller, noisy, timesteps, negative, cross, global_embed, cross_mask,
                keep, amp_dtype, device
            )
            wrong_errors = per_sample_mse(wrong, target)
            hinge, direction, margin_accuracy = contrastive_metrics(
                correct_errors, wrong_errors, args.contrast_margin
            )
            hinges.append(float(hinge))
            directions.append(float(direction))
            margins.append(float(margin_accuracy))
    controller.train()
    denoise = float(np.mean(denoise_values))
    brightness_hinge = float(np.mean(brightness_hinges)) if brightness_hinges else 0.0
    activity_hinge = float(np.mean(activity_hinges)) if activity_hinges else 0.0
    return {
        "denoise_loss": denoise,
        "brightness_contrast_loss": brightness_hinge,
        "activity_contrast_loss": activity_hinge,
        "brightness_direction_accuracy": float(np.mean(brightness_directions)),
        "activity_direction_accuracy": float(np.mean(activity_directions)),
        "brightness_margin_accuracy": float(np.mean(brightness_margins)),
        "activity_margin_accuracy": float(np.mean(activity_margins)),
        "objective": (
            denoise
            + args.brightness_contrast_weight * brightness_hinge
            + args.activity_contrast_weight * activity_hinge
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Train EDSA control adapters.")
    parser.add_argument("--train-manifest", default=str(CONTROL_DIR / "edsa_train.csv"))
    parser.add_argument("--val-manifest", default=str(CONTROL_DIR / "edsa_val.csv"))
    parser.add_argument("--attribute-cache", default=str(CONTROL_DIR / "teacher_attributes_2d.npy"))
    parser.add_argument("--metadata", default=str(CONTROL_DIR / "metadata.json"))
    parser.add_argument("--repo-dir", default=str(DEFAULT_REPO))
    parser.add_argument("--model-config", default=str(PROJECT_ROOT / "configs/model_config.json"))
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "models/stable_audio_open_1_0/model.safetensors"))
    parser.add_argument("--out-dir", default=str(DATA_DIR / "runs/edsa_control_adapter_v1"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--adapter-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--prompt-dropout", type=float, default=0.1)
    parser.add_argument("--control-dropout", type=float, default=0.05)
    parser.add_argument("--brightness-contrast-weight", type=float, default=0.5)
    parser.add_argument("--activity-contrast-weight", type=float, default=0.5)
    parser.add_argument("--contrast-margin", type=float, default=0.005)
    parser.add_argument("--contrast-start-epoch", type=int, default=2)
    parser.add_argument("--injection-layers", type=parse_layers, default=(6, 12, 18, 24))
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument(
        "--confirm-split", action="store_true",
        help="Confirm that the training and validation manifests have been verified.",
    )
    args = parser.parse_args()

    if args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError("batch-size and grad-accum must be positive")
    if not 0.0 <= args.prompt_dropout < 1.0 or not 0.0 <= args.control_dropout < 1.0:
        raise ValueError("dropout probabilities must be in [0,1)")
    if args.brightness_contrast_weight < 0 or args.activity_contrast_weight < 0:
        raise ValueError("contrast weights must be non-negative")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if not args.confirm_split:
        raise SystemExit("Verify your train/validation split before using --confirm-split.")
    train_path = Path(args.train_manifest).resolve()
    val_path = Path(args.val_manifest).resolve()
    if train_path == val_path:
        raise SystemExit("Training and validation must use different files.")
    for path in (train_path, val_path):
        if not path.is_file():
            raise SystemExit(f"Missing split file: {path}")
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from edsa_control_adapter import EDSAControlModel

    for key in ("train_manifest", "val_manifest", "attribute_cache", "metadata",
                "model_config", "checkpoint", "out_dir", "repo_dir"):
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    sys.path.insert(0, args.repo_dir)
    os.chdir(args.repo_dir)
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16

    train_dataset = GTRACachedDataset(
        args.train_manifest, args.max_train_samples, attribute_cache=args.attribute_cache
    )
    val_dataset = GTRACachedDataset(
        args.val_manifest, args.max_val_samples, attribute_cache=args.attribute_cache
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", drop_last=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", drop_last=False
    )
    print("train dataset:", json.dumps(describe_dataset(train_dataset), ensure_ascii=False))
    print("val dataset:", json.dumps(describe_dataset(val_dataset), ensure_ascii=False))
    print("loading frozen Stable Audio Open 1.0")
    diffusion, start_embed, total_embed, model_config = load_frozen_stable_audio(args, device)
    controller = EDSAControlModel(
        diffusion,
        metadata["train_attribute_mean"],
        metadata["train_attribute_std"],
        injection_layers=args.injection_layers,
        adapter_dim=args.adapter_dim,
        dropout=args.dropout,
    ).to(device)
    controller.train()
    counts = controller.trainable_parameter_counts()
    print("parameter counts:", json.dumps(counts))
    print("stage gates:", json.dumps(controller.gate_snapshots()))
    run_config = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "device": str(device),
        "model_sample_rate": model_config["sample_rate"],
        "dataset": {"train": describe_dataset(train_dataset), "val": describe_dataset(val_dataset)},
        "parameter_counts": counts,
        "args": vars(args),
        "control_config": controller.get_config(),
        "test_set_used": False,
    }
    (out_dir / "training_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if args.smoke_only:
        smoke_metrics = validate(
            controller, val_loader, start_embed, total_embed, device, amp_dtype, args
        )
        print("smoke validation:", json.dumps(smoke_metrics, ensure_ascii=False))
        print("Smoke test only: no optimizer step and no checkpoint written.")
        return

    parameters = list(controller.control_parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_updates = max(1, updates_per_epoch * args.epochs)

    def lr_factor(step):
        if args.warmup_steps > 0 and step < args.warmup_steps:
            return max(1e-3, (step + 1) / args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, total_updates - args.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.precision == "fp16")
    history = []
    best_objective = float("inf")
    best_epoch = 0
    optimizer_step = 0
    epochs_without_improvement = 0
    stop_training = False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, args.epochs + 1):
        controller.train()
        optimizer.zero_grad(set_to_none=True)
        running = {"total": [], "denoise": [], "brightness": [], "activity": []}
        contrast_active = epoch >= args.contrast_start_epoch
        for batch_index, batch in enumerate(train_loader):
            latent = batch["latent"].to(device, non_blocking=True)
            attributes = batch["attributes"].to(device, non_blocking=True)
            prompt = batch["prompt_embedding"].to(device, non_blocking=True)
            prompt_mask = batch["prompt_mask"].to(device, non_blocking=True)
            prompt_keep = (torch.rand(len(latent), device=device) >= args.prompt_dropout).to(prompt.dtype)
            control_keep = (torch.rand(len(latent), device=device) >= args.control_dropout).float()
            prompt = prompt * prompt_keep[:, None, None]
            cross, cross_mask, global_embed = make_conditioning(
                len(latent), prompt, prompt_mask, start_embed, total_embed, device
            )
            noisy, timesteps, target = noise_batch(latent)
            correct = predict(
                controller, noisy, timesteps, attributes, cross, global_embed, cross_mask,
                control_keep, amp_dtype, device
            )
            correct_errors = per_sample_mse(correct, target)
            denoise_loss = correct_errors.mean()
            scaler.scale(denoise_loss / args.grad_accum).backward()
            brightness_value = 0.0
            activity_value = 0.0
            if contrast_active:
                for index, weight, name in (
                    (0, args.brightness_contrast_weight, "brightness"),
                    (1, args.activity_contrast_weight, "activity"),
                ):
                    if weight <= 0:
                        continue
                    negative = make_attribute_negative(attributes, index)
                    if negative is None:
                        continue
                    wrong = predict(
                        controller, noisy, timesteps, negative, cross, global_embed,
                        cross_mask, control_keep, amp_dtype, device
                    )
                    wrong_errors = per_sample_mse(wrong, target)
                    hinge, _, _ = contrastive_metrics(
                        correct_errors.detach(), wrong_errors, args.contrast_margin,
                        active_mask=control_keep > 0
                    )
                    scaler.scale(weight * hinge / args.grad_accum).backward()
                    if name == "brightness":
                        brightness_value = float(hinge.detach())
                    else:
                        activity_value = float(hinge.detach())
            denoise_value = float(denoise_loss.detach())
            total_value = (
                denoise_value
                + args.brightness_contrast_weight * brightness_value
                + args.activity_contrast_weight * activity_value
            )
            running["total"].append(total_value)
            running["denoise"].append(denoise_value)
            running["brightness"].append(brightness_value)
            running["activity"].append(activity_value)
            should_step = (batch_index + 1) % args.grad_accum == 0 or batch_index + 1 == len(train_loader)
            if should_step:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                optimizer_step += 1
                if optimizer_step == 1 or optimizer_step % args.log_every == 0:
                    window = args.log_every * args.grad_accum
                    print(
                        f"epoch={epoch} step={optimizer_step} "
                        f"total={np.mean(running['total'][-window:]):.6f} "
                        f"denoise={np.mean(running['denoise'][-window:]):.6f} "
                        f"brightness_ctr={np.mean(running['brightness'][-window:]):.6f} "
                        f"activity_ctr={np.mean(running['activity'][-window:]):.6f} "
                        f"grad_norm={float(grad_norm):.4f} lr={scheduler.get_last_lr()[0]:.8f}"
                    )
                if args.max_steps is not None and optimizer_step >= args.max_steps:
                    stop_training = True
                    break

        validation = validate(
            controller, val_loader, start_embed, total_embed, device, amp_dtype, args
        )
        record = {
            "epoch": epoch,
            "optimizer_step": optimizer_step,
            "train_total_loss": float(np.mean(running["total"])),
            "train_denoise_loss": float(np.mean(running["denoise"])),
            "train_brightness_contrast_loss": float(np.mean(running["brightness"])),
            "train_activity_contrast_loss": float(np.mean(running["activity"])),
            "val": validation,
            "lr": scheduler.get_last_lr()[0],
            "stage_gates": controller.gate_snapshots(),
        }
        history.append(record)
        (out_dir / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("epoch result:", json.dumps(record, ensure_ascii=False))
        if validation["objective"] < best_objective:
            best_objective = validation["objective"]
            best_epoch = epoch
            epochs_without_improvement = 0
            atomic_torch_save(
                build_checkpoint(controller, args, epoch, best_objective, history),
                out_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1
        atomic_torch_save(
            build_checkpoint(
                controller, args, epoch, best_objective, history, optimizer=optimizer, scaler=scaler
            ),
            out_dir / "last_model.pt",
        )
        if stop_training:
            break
        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"early stopping after {args.patience} epochs without improvement")
            break

    summary = {
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "epochs_completed": len(history),
        "optimizer_steps": optimizer_step,
        "best_epoch": best_epoch,
        "best_val_objective": best_objective,
        "best_model": str(out_dir / "best_model.pt"),
        "last_model": str(out_dir / "last_model.pt"),
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else None
        ),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
