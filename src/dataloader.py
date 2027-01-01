"""DataLoaders for the train, validation and test sets."""

from torch.utils.data import DataLoader

import config
from dataset import get_datasets


def get_dataloaders(
    batch_size: int = config.BATCH_SIZE, normalize: bool = True
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train, val, test = get_datasets(normalize)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    loaders = get_dataloaders()
    for name, loader in zip(["Train", "Validation", "Test"], loaders):
        print(f"{name:<10} images: {len(loader.dataset):>6} | batches: {len(loader)}")
