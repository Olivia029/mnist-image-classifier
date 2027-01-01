"""Central configuration: paths and hyperparameters."""

from pathlib import Path

import torch

# ---------- Paths (independent of the working directory) ----------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
CHECKPOINT_PATH = MODELS_DIR / "model.pth"

# ---------- Data ----------
VAL_SIZE = 5_000  # held out from the 60,000 training images
SPLIT_SEED = 42  # fixed so every run uses the same train/validation split
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# ---------- Training ----------
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
NUM_EPOCHS = 10
SEEDS = [0, 1, 2, 3, 4]


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
