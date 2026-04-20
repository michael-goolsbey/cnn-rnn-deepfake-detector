from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Build the preprocessing pipeline for each dataset split.
# Training gets light augmentation, while validation and test use only
# the resizing and normalization needed for consistent evaluation.
def build_transforms(img_size: int = 224) -> dict[str, transforms.Compose]:
    return {
        "train": transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        "val": transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        "test": transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
    }


# Create an ImageFolder dataset for each split.
# This expects the standard folder layout:
# data_dir/
#   train/
#   val/
#   test/
def build_image_datasets(data_dir: str | Path, img_size: int = 224) -> dict[str, datasets.ImageFolder]:
    root = Path(data_dir)
    transforms_by_split = build_transforms(img_size=img_size)
    return {
        split: datasets.ImageFolder(root / split, transform=transforms_by_split[split])
        for split in ("train", "val", "test")
    }


# Build the datasets and wrap them in DataLoaders.
# The training loader shuffles data each epoch, while validation and test
# keep a stable order for repeatable evaluation.
def build_dataloaders(
    data_dir: str | Path,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
) -> tuple[dict[str, datasets.ImageFolder], dict[str, DataLoader], list[str]]:
    image_datasets = build_image_datasets(data_dir=data_dir, img_size=img_size)
    dataloaders = {
        split: DataLoader(
            image_datasets[split],
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
        )
        for split in ("train", "val", "test")
    }

    # Pull the class names from the training split so the rest of the
    # pipeline knows the label order used by ImageFolder.
    class_names = image_datasets["train"].classes
    return image_datasets, dataloaders, class_names
