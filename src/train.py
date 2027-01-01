"""Train the MLP on MNIST over several seeds and save metrics and a checkpoint.

Each epoch reports training loss/accuracy and validation loss/accuracy.
The test set is evaluated only once per seed, after training has finished.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from dataloader import get_dataloaders
from model import NeuralNetwork


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Train for one epoch. Returns (mean loss, accuracy %) over the epoch."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100 * correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float]:
    """Returns (mean loss, accuracy %) on the given loader."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100 * correct / total


def run(
    seed: int,
    normalize: bool,
    epochs: int,
    lr: float,
    batch_size: int,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    """Train one model from scratch with the given seed."""
    set_seed(seed)
    train_loader, val_loader, test_loader = get_dataloaders(batch_size, normalize)

    model = NeuralNetwork().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        for key, value in zip(history, [train_loss, train_acc, val_loss, val_acc]):
            history[key].append(value)

        print(
            f"[seed {seed}] Epoch {epoch:>2}/{epochs} | "
            f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.2f}% | "
            f"Val loss: {val_loss:.4f} | Val acc: {val_acc:.2f}%"
        )

    # Single evaluation on the test set, after training is finished.
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"[seed {seed}] Test loss: {test_loss:.4f} | Test acc: {test_acc:.2f}%\n")

    return model, {"seed": seed, "history": history, "test_loss": test_loss, "test_acc": test_acc}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Only scale pixels to [0, 1], without mean/std normalization.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.CHECKPOINT_PATH,
        help="Where to save the model trained with the first seed.",
    )
    parser.add_argument("--no-checkpoint", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    normalize = not args.no_normalize
    device = config.get_device()
    tag = "normalized" if normalize else "raw"
    print(f"Device: {device} | Preprocessing: {tag} | Seeds: {args.seeds}\n")

    runs = []
    for i, seed in enumerate(args.seeds):
        model, result = run(seed, normalize, args.epochs, args.lr, args.batch_size, device)
        runs.append(result)

        if i == 0 and not args.no_checkpoint:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"state_dict": model.state_dict(), "normalize": normalize, "seed": seed},
                args.checkpoint,
            )
            print(f"Checkpoint saved to {args.checkpoint}\n")

    test_accs = np.array([r["test_acc"] for r in runs])
    summary = {
        "test_acc_mean": float(test_accs.mean()),
        "test_acc_std": float(test_accs.std(ddof=1)) if len(runs) > 1 else 0.0,
    }
    metrics = {
        "config": {
            "normalize": normalize,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "val_size": config.VAL_SIZE,
            "seeds": args.seeds,
            "device": str(device),
        },
        "summary": summary,
        "runs": runs,
    }

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = config.RESULTS_DIR / f"metrics_{tag}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(
        f"Test accuracy over {len(runs)} seed(s): "
        f"{summary['test_acc_mean']:.2f} ± {summary['test_acc_std']:.2f}%"
    )
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
