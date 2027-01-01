"""Predict a digit with the trained model.

Examples:
    python src/predict.py                       # random image from the test set
    python src/predict.py --index 42            # a specific test image
    python src/predict.py --image examples/digit_7.png  # example image
    python src/predict.py --image path/to/your_digit.png --save prediction.png
"""

import argparse
import random
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import datasets

import config
from dataset import get_transform
from model import NeuralNetwork


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[NeuralNetwork, bool]:
    """Load the checkpoint. Returns (model, whether inputs must be normalized)."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = NeuralNetwork().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["normalize"]


def preprocess_image(path: Path) -> Image.Image:
    """Convert an arbitrary image into an MNIST-like 28x28 grayscale image.

    MNIST digits are white on a black background, roughly 20x20 pixels,
    centred in a 28x28 frame. Photos or drawings are usually dark on light,
    so the colours are inverted when the background is bright.
    """
    image = ImageOps.exif_transpose(Image.open(path)).convert("L")
    if np.asarray(image).mean() > 127:
        image = ImageOps.invert(image)

    # Crop to the digit, ignoring faint background noise.
    mask = image.point(lambda p: 255 if p > 50 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        raise ValueError(f"No digit found in {path}")
    image = image.crop(bbox)

    # Fit into 20x20 keeping the aspect ratio and paste into a 28x28 frame.
    image.thumbnail((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))

    # Like the original MNIST, centre the digit by its centre of mass.
    # An MLP is not translation-invariant, so this matters a lot.
    pixels = np.asarray(canvas, dtype=float)
    ys, xs = np.indices(pixels.shape)
    cy, cx = (ys * pixels).sum() / pixels.sum(), (xs * pixels).sum() / pixels.sum()
    return canvas.transform(
        (28, 28),
        Image.Transform.AFFINE,
        (1, 0, cx - 13.5, 0, 1, cy - 13.5),
        resample=Image.Resampling.BILINEAR,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="Path to your own digit image.")
    source.add_argument("--index", type=int, help="Index of a test-set image.")
    parser.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH)
    parser.add_argument(
        "--save",
        type=Path,
        help="Save the figure to this path instead of opening a window.",
    )
    args = parser.parse_args()
    if args.image and not args.image.is_file():
        parser.error(f"image not found: {args.image}")
    return args


def main() -> None:
    args = parse_args()
    device = config.get_device()
    model, normalize = load_model(args.checkpoint, device)
    transform = get_transform(normalize)

    if args.image:
        image = preprocess_image(args.image)
        label, title = None, args.image.name
    else:
        test_set = datasets.MNIST(root=config.DATA_DIR, train=False, download=True)
        index = args.index if args.index is not None else random.randrange(len(test_set))
        image, label = test_set[index]
        title = f"Test image #{index}"

    with torch.no_grad():
        logits = model(transform(image).unsqueeze(0).to(device))
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    prediction = int(probs.argmax())
    print(f"Prediction: {prediction} (confidence {probs[prediction]:.1%})")
    if label is not None:
        print(f"Ground truth: {label}")

    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(8, 3.5))
    ax_img.imshow(image, cmap="gray")
    ax_img.set_title(title if label is None else f"{title} (true: {label})")
    ax_img.axis("off")

    colors = ["#cccccc"] * 10
    colors[prediction] = "#257de0"
    ax_bar.bar(range(10), probs, color=colors)
    ax_bar.set_xticks(range(10))
    ax_bar.set_ylim(0, 1)
    ax_bar.set_xlabel("Digit")
    ax_bar.set_ylabel("Probability (softmax)")
    ax_bar.set_title(f"Prediction: {prediction} ({probs[prediction]:.1%})")
    fig.tight_layout()

    # Without a display (e.g. a server) matplotlib falls back to a
    # non-interactive backend, so save the figure instead of showing it.
    interactive = matplotlib.get_backend().lower() not in {"agg", "pdf", "svg", "ps"}
    if args.save or not interactive:
        output = args.save or config.RESULTS_DIR / "prediction.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150)
        print(f"Figure saved to {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
