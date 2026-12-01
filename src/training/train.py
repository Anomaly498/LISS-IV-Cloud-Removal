"""Train the small U-Net on synthetic cloudy/clean RGB pairs."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import SyntheticCloudDataset, find_clean_images
from src.models.unet import UNetReconstructor
from src.utils.metrics import mae, psnr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"), help="Folder of clean RGB images")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("validation-fraction must be between 0 and 1")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    image_paths = find_clean_images(args.data_dir)
    if len(image_paths) < 2:
        raise RuntimeError(
            f"Need at least 2 clean images under {args.data_dir}; no dataset is downloaded automatically."
        )
    shuffled = list(image_paths)
    random.Random(args.seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * args.validation_fraction))
    validation_count = min(validation_count, len(shuffled) - 1)
    validation_paths = shuffled[:validation_count]
    train_paths = shuffled[validation_count:]

    train_data = SyntheticCloudDataset(train_paths, args.image_size, args.seed, fixed_corruption=False)
    validation_data = SyntheticCloudDataset(validation_paths, args.image_size, args.seed + 10_000, fixed_corruption=True)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment.")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = UNetReconstructor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_function = nn.L1Loss()
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "training_log.csv"
    best_validation_loss = float("inf")

    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=("epoch", "train_l1", "validation_l1", "validation_mae", "validation_psnr_db"))
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_loss_sum = 0.0
            train_samples = 0
            for batch in train_loader:
                cloudy = batch["cloudy"].to(device)
                target = batch["target"].to(device)
                optimizer.zero_grad(set_to_none=True)
                reconstruction = model(cloudy)
                loss = loss_function(reconstruction, target)
                loss.backward()
                optimizer.step()
                train_loss_sum += loss.item() * cloudy.size(0)
                train_samples += cloudy.size(0)

            model.eval()
            val_loss_sum = val_mae_sum = val_psnr_sum = 0.0
            val_samples = 0
            with torch.no_grad():
                for batch in validation_loader:
                    cloudy = batch["cloudy"].to(device)
                    target = batch["target"].to(device)
                    reconstruction = model(cloudy)
                    count = cloudy.size(0)
                    val_loss_sum += loss_function(reconstruction, target).item() * count
                    val_mae_sum += mae(reconstruction, target).item() * count
                    val_psnr_sum += psnr(reconstruction, target).item() * count
                    val_samples += count

            record = {
                "epoch": epoch,
                "train_l1": train_loss_sum / train_samples,
                "validation_l1": val_loss_sum / val_samples,
                "validation_mae": val_mae_sum / val_samples,
                "validation_psnr_db": val_psnr_sum / val_samples,
            }
            writer.writerow(record)
            log_file.flush()
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "image_size": args.image_size,
                "base_channels": 16,
                "seed": args.seed,
                "validation_l1": record["validation_l1"],
                "note": "Synthetic RGB cloud reconstruction baseline; not verified LISS-IV performance.",
            }
            torch.save(checkpoint, checkpoint_dir / "last.pt")
            if record["validation_l1"] < best_validation_loss:
                best_validation_loss = record["validation_l1"]
                torch.save(checkpoint, checkpoint_dir / "best.pt")
            print(
                f"Epoch {epoch:03d}/{args.epochs}: train L1={record['train_l1']:.4f}, "
                f"val L1={record['validation_l1']:.4f}, MAE={record['validation_mae']:.4f}, "
                f"PSNR={record['validation_psnr_db']:.2f} dB"
            )

    print(f"Training log: {log_path}")
    print(f"Checkpoints: {checkpoint_dir}")


if __name__ == "__main__":
    main()
