"""MNIST datasets with a fixed train/validation split."""

import torch
from torch.utils.data import Dataset, random_split
from torchvision import datasets, transforms

import config


def get_transform(normalize: bool = True) -> transforms.Compose:
    steps = [transforms.ToTensor()]
    if normalize:
        steps.append(transforms.Normalize((config.MNIST_MEAN,), (config.MNIST_STD,)))
    return transforms.Compose(steps)


def get_datasets(normalize: bool = True) -> tuple[Dataset, Dataset, Dataset]:
    """Return (train, validation, test) datasets.

    The official 60,000-image training set is split into 55,000 training and
    5,000 validation images. The test set is only used for the final evaluation.
    """
    transform = get_transform(normalize)

    full_train = datasets.MNIST(
        root=config.DATA_DIR, train=True, download=True, transform=transform
    )
    test = datasets.MNIST(
        root=config.DATA_DIR, train=False, download=True, transform=transform
    )

    generator = torch.Generator().manual_seed(config.SPLIT_SEED)
    train, val = random_split(
        full_train,
        [len(full_train) - config.VAL_SIZE, config.VAL_SIZE],
        generator=generator,
    )
    return train, val, test
