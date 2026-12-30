"""Train PEAQ-Fusion on brightness and activity targets."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from modules.peaq_fusion.losses import compute_loss
from training.attributes import CalibratedGlobalDataset, model_inputs
from training.utils import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "global_attributes_deam_v2_final_split"
DEFAULT_EMBEDDING_CSV = DATA_DIR / "poem_embeddings_5x512.csv"
DEFAULT_POKA_CSV = DATA_DIR / "poem_poka_theme_emotion_final.csv"


def parse_args():
    parser = argparse.ArgumentParser(description="Train the DEAM-calibrated global Q-Former.")
    parser.add_argument(
        "--train-csv", type=Path, default=DATASET_DIR / "train_global_attributes_deam_v2.csv"
    )
    parser.add_argument(
        "--val-csv", type=Path, default=DATASET_DIR / "val_global_attributes_deam_v2.csv"
    )
    parser.add_argument("--dataset-report", type=Path, default=DATASET_DIR / "dataset_report.json")
    parser.add_argument("--embedding-csv", type=Path, default=DEFAULT_EMBEDDING_CSV)
    parser.add_argument("--poka-csv", type=Path, default=DEFAULT_POKA_CSV)
    parser.add_argument(
        "--out-dir", type=Path, default=DATA_DIR / "runs/calibrated_global_qformer_v1"
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--monotonic-weight", type=float, default=0.5)
    parser.add_argument("--invariance-weight", type=float, default=0.1)
    parser.add_argument("--semantic-rank-weight", type=float, default=0.1)
    parser.add_argument("--residual-weight", type=float, default=0.01)
    parser.add_argument("--brightness-margin", type=float, default=0.05)
    parser.add_argument("--activity-margin", type=float, default=0.08)
    parser.add_argument("--semantic-margin", type=float, default=0.002)
    parser.add_argument("--counterfactual-low", type=float, default=0.125)
    parser.add_argument("--counterfactual-high", type=float, default=0.875)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--high-conf-only", action="store_true")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument(
        "--confirm-split", action="store_true",
        help="Confirm that the training and validation manifests have been verified.",
    )
    return parser.parse_args()


def run_epoch(model, loader, optimizer, device, target_std, args, train):
    model.train(train)
    sums = {}
    count = 0
    for batch in loader:
        inputs = model_inputs(batch, device)
        target = batch["target"].to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            auxiliary = model(**inputs, return_aux=True)
            prediction = auxiliary["prediction"]
            loss, metrics = compute_loss(
                model, prediction, auxiliary, target, inputs, target_std, args, train
            )
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                metrics["gradient_norm"] = clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        batch_size = target.shape[0]
        for name, value in metrics.items():
            sums[name] = sums.get(name, 0.0) + float(value.detach().cpu()) * batch_size
        count += batch_size
    return {name: value / count for name, value in sums.items()}


def main():
    args = parse_args()
    if not args.confirm_split:
        raise SystemExit("Verify your train/validation split before using --confirm-split.")
    train_path = Path(args.train_csv).resolve()
    val_path = Path(args.val_csv).resolve()
    if train_path == val_path:
        raise SystemExit("Training and validation must use different files.")
    for path in (train_path, val_path):
        if not path.is_file():
            raise SystemExit(f"Missing split file: {path}")
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from calibrated_global_qformer import ATTRIBUTE_NAMES, CalibratedGlobalQFormer

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    report = json.loads(args.dataset_report.read_text(encoding="utf-8"))
    prototypes = report["prototypes"]
    low = torch.tensor(
        [prototypes["brightness_low_v"], prototypes["activity_low_a"]], dtype=torch.float32
    )
    high = torch.tensor(
        [prototypes["brightness_high_v"], prototypes["activity_high_a"]], dtype=torch.float32
    )
    target_std = torch.tensor(report["train_target_std"], dtype=torch.float32, device=device)
    train_set = CalibratedGlobalDataset(
        args.train_csv, args.embedding_csv, args.poka_csv, args.high_conf_only
    )
    val_set = CalibratedGlobalDataset(
        args.val_csv, args.embedding_csv, args.poka_csv, args.high_conf_only
    )
    model = CalibratedGlobalQFormer(
        low_prototypes=low,
        high_prototypes=high,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(
        {
            "model": "CalibratedGlobalQFormer",
            "attribute_names": list(ATTRIBUTE_NAMES),
            "low_prototypes": low.tolist(),
            "high_prototypes": high.tolist(),
            "target_std": target_std.cpu().tolist(),
            "train_samples": len(train_set),
            "val_samples": len(val_set),
            "train_skipped": train_set.skipped,
            "val_skipped": val_set.skipped,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "test_set_used": False,
        }
    )
    (args.out_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "train_samples": len(train_set),
                "val_samples": len(val_set),
                "low_prototypes": low.tolist(),
                "high_prototypes": high.tolist(),
                "target_std": target_std.cpu().tolist(),
                "trainable_parameters": config["trainable_parameters"],
                "device": str(device),
            },
            ensure_ascii=False,
        )
    )

    if args.smoke_only:
        batch = next(iter(val_loader))
        inputs = model_inputs(batch, device)
        target = batch["target"].to(device)
        with torch.no_grad():
            auxiliary = model(**inputs, return_aux=True)
            _, metrics = compute_loss(
                model,
                auxiliary["prediction"],
                auxiliary,
                target,
                inputs,
                target_std,
                args,
                train=False,
            )
        print("prediction shape:", tuple(auxiliary["prediction"].shape))
        print("target shape:", tuple(target.shape))
        print("metrics:", {key: round(float(value.cpu()), 6) for key, value in metrics.items()})
        print("Smoke test only: no optimizer step and no checkpoint written.")
        return

    history = []
    best_validation = float("inf")
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, target_std, args, True)
        val_metrics = run_epoch(model, val_loader, None, device, target_std, args, False)
        scheduler.step(val_metrics["loss"])
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)
        (args.out_dir / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"epoch={epoch:03d} lr={record['lr']:.8f} "
            f"train={train_metrics['loss']:.6f} val={val_metrics['loss']:.6f} "
            f"mse=({val_metrics['brightness_mse']:.6f},{val_metrics['activity_mse']:.6f}) "
            f"response=({val_metrics['v_response']:.3f},{val_metrics['a_response']:.3f}) "
            f"semantic_gap={val_metrics['semantic_brightness_gap']:.6f}"
        )
        if val_metrics["loss"] < best_validation - 1e-7:
            best_validation = val_metrics["loss"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "config": config,
                },
                args.out_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= args.patience:
            print(f"early stopping at epoch {epoch}")
            break
    print("best validation loss:", best_validation)
    print("best checkpoint:", args.out_dir / "best_model.pt")


if __name__ == "__main__":
    main()
