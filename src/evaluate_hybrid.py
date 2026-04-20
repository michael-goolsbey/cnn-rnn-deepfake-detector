from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import build_dataloaders
from .metrics import compute_metrics, get_predictions, print_metrics
from .models.cnn_rnn_hybrid import CNNRNNSpatial


# Define the command-line options used for evaluation.
# These defaults assume the standard project layout for data,
# checkpoints, and saved results.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the CNN/RNN hybrid deepfake detector.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/cnn_rnn_spatial_best.pth"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--metrics-out", type=Path, default=Path("results/hybrid_test_metrics.json"))
    return parser.parse_args()


# Load the saved model, run it on the test split, and write the final
# evaluation metrics to disk for later analysis.
def main() -> None:
    args = parse_args()

    # Stop early if the requested checkpoint does not exist.
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    # Use the GPU when available, otherwise fall back to CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Rebuild the dataloaders so evaluation uses the same input pipeline
    # as training.
    _, dataloaders, class_names = build_dataloaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"Classes: {class_names}")

    # Recreate the model architecture and load the learned weights.
    model = CNNRNNSpatial()
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)

    # Run inference on the test set and summarize the results.
    labels, preds = get_predictions(model, dataloaders["test"], device)
    metrics = compute_metrics(labels, preds)
    print_metrics(metrics)

    # Save the metrics as JSON so they can be reused in reports or plots.
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics to {args.metrics_out}")


if __name__ == "__main__":
    main()
