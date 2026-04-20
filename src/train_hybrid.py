from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn, optim

from .data import build_dataloaders
from .models.cnn_rnn_hybrid import CNNRNNSpatial


# Train the hybrid model for a fixed number of epochs, track the training
# and validation accuracy, and save the best-performing checkpoint.
def train_model(model, criterion, optimizer, dataloaders, image_datasets, device, checkpoint_path: Path, num_epochs: int = 10):
    model.to(device)
    best_val_acc = 0.0
    history: list[dict[str, float]] = []

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        # -----------------------------
        # Training phase
        # -----------------------------
        model.train()
        running_corrects = 0

        for inputs, labels in dataloaders["train"]:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_corrects += torch.sum(preds == labels).item()

        train_acc = running_corrects / len(image_datasets["train"])
        print(f"Train Acc: {train_acc:.4f}")

        # -----------------------------
        # Validation phase
        # -----------------------------
        model.eval()
        val_corrects = 0
        with torch.no_grad():
            for inputs, labels in dataloaders["val"]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == labels).item()

        val_acc = val_corrects / len(image_datasets["val"])
        print(f"Val Acc: {val_acc:.4f}")

        # Save a compact training record so the learning curve can be
        # reviewed later without rerunning the experiment.
        history.append({
            "epoch": epoch + 1,
            "train_acc": train_acc,
            "val_acc": val_acc,
        })

        # Keep only the best checkpoint based on validation accuracy.
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)

    print(f"\nBest Val Acc: {best_val_acc:.4f}")
    return model, history


# Define the command-line arguments used to control training.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the CNN/RNN hybrid deepfake detector.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/cnn_rnn_spatial_best.pth"))
    parser.add_argument("--history-out", type=Path, default=Path("results/hybrid_train_history.json"))
    return parser.parse_args()


# Set up the training pipeline, run training, and save the recorded history.
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    image_datasets, dataloaders, class_names = build_dataloaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"Classes: {class_names}")

    model = CNNRNNSpatial()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    _, history = train_model(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        dataloaders=dataloaders,
        image_datasets=image_datasets,
        device=device,
        checkpoint_path=args.checkpoint,
        num_epochs=args.epochs,
    )

    args.history_out.parent.mkdir(parents=True, exist_ok=True)
    args.history_out.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved training history to {args.history_out}")
    print(f"Saved best checkpoint to {args.checkpoint}")


if __name__ == "__main__":
    main()
