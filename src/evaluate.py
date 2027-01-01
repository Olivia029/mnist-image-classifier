"""Generate the figures used in the README.

- results/curves.png: train vs validation loss and accuracy (mean ± std over seeds)
- results/confusion_matrix.png: confusion matrix on the test set
- results/misclassified.png: examples of misclassified test images

Run after `python src/train.py`.
"""

import json

import matplotlib

matplotlib.use("Agg")  # only saves files, never opens a window

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets

import config
from dataset import get_transform
from predict import load_model

TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"
TEXT_SECONDARY = "#666666"


def style_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_curves(metrics_name: str = "metrics_normalized.json") -> None:
    metrics = json.loads((config.RESULTS_DIR / metrics_name).read_text())
    histories = [run["history"] for run in metrics["runs"]]
    epochs = np.arange(1, len(histories[0]["train_loss"]) + 1)
    n_seeds = len(histories)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    panels = [("loss", "Cross-entropy loss"), ("acc", "Accuracy (%)")]
    for ax, (metric, ylabel) in zip(axes, panels):
        for split, color, name in [
            ("train", TRAIN_COLOR, "Train"),
            ("val", VAL_COLOR, "Validation"),
        ]:
            values = np.array([h[f"{split}_{metric}"] for h in histories])
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            ax.plot(epochs, mean, color=color, linewidth=2, marker="o", markersize=4, label=name)
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.2, linewidth=0)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_xticks(epochs)
        style_axis(ax)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Training curves (mean ± std over {n_seeds} seeds)")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "curves.png", dpi=150)
    plt.close(fig)


@torch.no_grad()
def predict_test_set(device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, datasets.MNIST]:
    model, normalize = load_model(config.CHECKPOINT_PATH, device)
    test_set = datasets.MNIST(
        root=config.DATA_DIR, train=False, download=True, transform=get_transform(normalize)
    )
    loader = DataLoader(test_set, batch_size=256, shuffle=False)

    all_labels, all_preds, all_conf = [], [], []
    for images, labels in loader:
        probs = torch.softmax(model(images.to(device)), dim=1).cpu()
        conf, preds = probs.max(dim=1)
        all_labels.append(labels)
        all_preds.append(preds)
        all_conf.append(conf)

    raw_test_set = datasets.MNIST(root=config.DATA_DIR, train=False, download=True)
    return (
        torch.cat(all_labels).numpy(),
        torch.cat(all_preds).numpy(),
        torch.cat(all_conf).numpy(),
        raw_test_set,
    )


def plot_confusion_matrix(labels: np.ndarray, preds: np.ndarray) -> None:
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=range(10)).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title(f"Confusion matrix on the test set (accuracy {100 * (labels == preds).mean():.2f}%)")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def plot_misclassified(
    labels: np.ndarray, preds: np.ndarray, conf: np.ndarray, raw_test_set, n: int = 16
) -> None:
    # Most confident mistakes first: they are the most informative.
    wrong = np.where(labels != preds)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:n]

    cols = 8
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 2.1))
    for ax in axes.flat:
        ax.axis("off")
    for ax, idx in zip(axes.flat, wrong):
        image, _ = raw_test_set[idx]
        ax.imshow(image, cmap="gray")
        ax.set_title(f"true {labels[idx]} → {preds[idx]}\n{conf[idx]:.1%}", fontsize=9)
    fig.suptitle(f"Most confident mistakes ({(labels != preds).sum()} errors in total)")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "misclassified.png", dpi=150)
    plt.close(fig)


def main() -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_curves()

    labels, preds, conf, raw_test_set = predict_test_set(config.get_device())
    plot_confusion_matrix(labels, preds)
    plot_misclassified(labels, preds, conf, raw_test_set)
    print(f"Figures saved to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
