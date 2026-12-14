"""Train the road-sign multi-task CNN."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from roadsign.data import build_datasets
from roadsign.engine import run_epoch
from roadsign.model import RoadSignMultiTaskCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds, val_ds, _ = build_datasets(args.data_dir, args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda"
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda"
    )

    model = RoadSignMultiTaskCNN(num_classes=43).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        val_metrics = run_epoch(model, val_loader, device)
        scheduler.step(val_metrics["loss"])
        record = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
        history.append(record)

        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"Train loss: {train_metrics['loss']:.4f} | "
              f"Val loss: {val_metrics['loss']:.4f}")
        print(f"Val sign accuracy: {val_metrics['sign_accuracy']:.4f}")
        print(f"Val occlusion precision: {val_metrics['occlusion_precision']:.4f} | "
              f"recall: {val_metrics['occlusion_recall']:.4f} | "
              f"F1: {val_metrics['occlusion_f1']:.4f}")

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "num_classes": 43,
                "image_size": 64,
                "epoch": epoch,
                "validation_metrics": val_metrics,
            }, output_dir / "best_model.pth")
            print("Saved best checkpoint.")

    with open(output_dir / "training_history.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
    print(f"\nTraining complete. Best model: {output_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()
