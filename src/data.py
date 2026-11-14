"""CIFAR-10/100 data loaders following the paper's 45k/5k/10k split.

The 50,000 training images are split once (fixed seed) into 45,000 training and
5,000 validation examples. The validation set is used only to fit temperature
scaling, never for training. Test is the standard 10,000-image set.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Per-dataset channel statistics (standard values used across the literature).
_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}
_NUM_CLASSES = {"cifar10": 10, "cifar100": 100}
_DATASET_CLS = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}

VAL_SIZE = 5000
SPLIT_SEED = 42


@dataclass
class DataBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    num_classes: int


def _transforms(dataset: str, train: bool) -> transforms.Compose:
    mean, std = _STATS[dataset]
    if train:
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    return transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean, std)]
    )


def _split_indices(n: int, val_size: int, seed: int) -> tuple[list[int], list[int]]:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    return perm[val_size:], perm[:val_size]  # train, val


def get_loaders(
    dataset: str,
    data_dir: str = "data",
    batch_size: int = 128,
    num_workers: int = 2,
    limit_train: int | None = None,
    download: bool = True,
) -> DataBundle:
    """Build train/val/test loaders with the 45k/5k/10k convention."""
    dataset = dataset.lower()
    if dataset not in _DATASET_CLS:
        raise ValueError(f"unknown dataset {dataset!r}")
    cls = _DATASET_CLS[dataset]

    # Two views of the 50k train set: augmented (train) and clean (val).
    train_full = cls(data_dir, train=True, download=download,
                     transform=_transforms(dataset, train=True))
    val_full = cls(data_dir, train=True, download=False,
                   transform=_transforms(dataset, train=False))
    test_set = cls(data_dir, train=False, download=download,
                   transform=_transforms(dataset, train=False))

    train_idx, val_idx = _split_indices(len(train_full), VAL_SIZE, SPLIT_SEED)
    if limit_train is not None:
        train_idx = train_idx[:limit_train]

    train_set = Subset(train_full, train_idx)
    val_set = Subset(val_full, val_idx)

    common = dict(num_workers=num_workers, pin_memory=False)
    return DataBundle(
        train=DataLoader(train_set, batch_size=batch_size, shuffle=True,
                         drop_last=False, **common),
        val=DataLoader(val_set, batch_size=batch_size, shuffle=False, **common),
        test=DataLoader(test_set, batch_size=batch_size, shuffle=False, **common),
        num_classes=_NUM_CLASSES[dataset],
    )
