"""Evaluate the saved model on the held-out GTSRB test split."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from roadsign.data import build_datasets
from roadsign.engine import run_epoch
from roadsign.model import RoadSignMultiTaskCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/best_model.pth")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", default="outputs/test_metrics.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = RoadSignMultiTaskCNN(checkpoint.get("num_classes", 43)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    _, _, test_ds = build_datasets(args.data_dir)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    metrics = run_epoch(model, test_loader, device)
    print("\nTEST RESULTS")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print(f"Metrics saved to {args.output}")


if __name__ == "__main__":
    main()
