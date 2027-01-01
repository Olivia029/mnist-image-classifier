# MNIST Image Classifier using PyTorch

A fully connected neural network (multi-layer perceptron) implemented in **PyTorch** to classify handwritten digits from the MNIST dataset.

**Result:** 97.45 ± 0.36% test accuracy (mean ± std over 5 seeds).

This project was developed as a learning exercise to practise the complete supervised learning workflow in PyTorch:

- Loading the dataset and splitting it into train, validation and test sets
- Creating mini-batches with `DataLoader`
- Implementing and training a neural network in PyTorch
- Tracking training and validation metrics and evaluating on the test set only once
- Reporting results over several random seeds
- Saving the model and predicting on new images, including your own

---

## Installation

Tested with **Python 3.12**.

```bash
git clone https://github.com/Olivia029/mnist-image-classifier.git
cd mnist-image-classifier

python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
pip install -r requirements.txt
```

## Usage

All commands are run from the repository root. MNIST is downloaded to `data/` the first time.

**Train** (5 seeds by default; saves `models/model.pth` and `results/metrics_normalized.json`):

```bash
python src/train.py
python src/train.py --seeds 0 --epochs 5   # quick single run
python src/train.py --help                 # all options
```

**Generate the figures** (learning curves, confusion matrix, misclassified examples):

```bash
python src/evaluate.py
```

**Predict:**

```bash
python src/predict.py                        # random image from the test set
python src/predict.py --index 42             # a specific test image
python src/predict.py --image examples/digit_7.png                          # example image in the repo
python src/predict.py --image path/to/your_digit.png                         # your own image
python src/predict.py --image examples/digit_7.png --save prediction.png     # no display needed
```

For your own image, `predict.py` converts it to grayscale, inverts the colours if the background is light, crops the digit, resizes it to 20×20 and centres it by its centre of mass in a 28×28 frame, as in the original MNIST preprocessing. It prints and plots the predicted digit together with the softmax probability of each class.

**Run the tests:**

```bash
pytest
```

---

## Dataset

- **Training:** 55,000 images, taken from the official 60,000-image training set.
- **Validation:** 5,000 images held out from the training set (fixed split, seed 42). They are used to track progress during training.
- **Test:** the official 10,000 test images. They are used **only once**, after training has finished.
- 28 × 28 grayscale images, 10 classes (digits 0–9).

**Preprocessing:** pixels are scaled to [0, 1] and then normalised with the MNIST mean and standard deviation (`Normalize((0.1307,), (0.3081,))`). The effect of this step is measured in [Results](#effect-of-normalisation).

---

## Model Architecture

```
Input (1 × 28 × 28)
  → Flatten (784)
  → Linear(784 → 128) → ReLU
  → Linear(128 → 64)  → ReLU
  → Linear(64 → 10)   → logits
```

The network outputs **logits**, which go directly into `CrossEntropyLoss`. It has no Softmax layer because `CrossEntropyLoss` already applies log-softmax internally. Softmax is only used in `predict.py` to display class probabilities.

## Training Configuration

All hyperparameters are defined in [`src/config.py`](src/config.py) and can be overridden from the command line.

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Epochs | 10 |
| Batch size | 64 |
| Seeds | 0, 1, 2, 3, 4 |

---

## Results

### Test accuracy

| Preprocessing | Test accuracy (mean ± std, 5 seeds) |
|---------------|-------------------------------------|
| Normalised (default) | **97.45 ± 0.36%** |
| Scaling to [0, 1] only | 97.55 ± 0.26% |

Across seeds, test accuracy ranges from 97.16% to 97.97%. This is why a single run is not a reliable figure.

The saved checkpoint (`models/model.pth`) comes from seed 0, which was fixed as the checkpoint seed before training. It reaches 97.97% on the test set, the highest of the five runs. The mean above is the more representative figure.

### Training progression

Mean over 5 seeds, normalised preprocessing. Train metrics are averaged over each epoch while the weights are being updated.

| Epoch | Train loss | Train acc. | Val. loss | Val. acc. |
|------:|-----------:|-----------:|----------:|----------:|
| 1 | 0.280 | 91.76% | 0.165 | 94.96 ± 0.21% |
| 2 | 0.117 | 96.41% | 0.120 | 96.36 ± 0.19% |
| 3 | 0.082 | 97.43% | 0.110 | 96.77 ± 0.33% |
| 4 | 0.064 | 98.00% | **0.091** | 97.21 ± 0.15% |
| 5 | 0.051 | 98.35% | 0.094 | 97.17 ± 0.29% |
| 6 | 0.041 | 98.64% | 0.099 | 97.13 ± 0.29% |
| 7 | 0.035 | 98.83% | 0.094 | 97.37 ± 0.10% |
| 8 | 0.030 | 99.01% | 0.098 | 97.35 ± 0.22% |
| 9 | 0.027 | 99.09% | 0.098 | 97.49 ± 0.15% |
| 10 | 0.024 | 99.19% | 0.108 | 97.30 ± 0.18% |

All per-epoch values for every seed are in [`results/metrics_normalized.json`](results/metrics_normalized.json) and [`results/metrics_raw.json`](results/metrics_raw.json).

![Training curves](results/curves.png)

### Discussion

- **Fast improvement, then a plateau.** Validation accuracy rises quickly during the first 4 epochs and then stays between about 97.1% and 97.5%. The differences between later epochs are about the same size as the variation between seeds.
- **Onset of overfitting.** Training loss keeps falling (from 0.064 to 0.024 between epochs 4 and 10), but validation loss reaches its minimum at epoch 4 and then drifts upwards. By epoch 10, train accuracy (99.2%) is about 2 points above validation accuracy (97.3%). Training for longer would not help; early stopping or regularisation (dropout, weight decay) are the natural next steps.
- **Epochs were not selected on the test set.** All runs train for a fixed 10 epochs, and the test set is evaluated once at the end.

### Effect of normalisation

Normalising the inputs makes the first epochs faster: after epoch 1, validation accuracy is 94.96% versus 93.90% without normalisation. The final test accuracy is the same within seed-to-seed variation (97.45 ± 0.36% vs 97.55 ± 0.26%). Normalisation is kept as the default because it is standard practice and speeds up early training, not because it improves the final result here.

### Errors

![Confusion matrix](results/confusion_matrix.png)

Confusion matrix of the saved checkpoint on the test set. The most frequent confusions are 9 → 4 (18 images) and 3 → 5 (11 images), which are pairs of digits with similar shapes.

![Most confident mistakes](results/misclassified.png)

These are the misclassified test images on which the model was most confident. Several are genuinely ambiguous, even for a human reader. Others are wrong with 99.9–100% confidence, which shows that softmax outputs are **not** calibrated probabilities.

### Prediction on a custom image

A hand-drawn digit ([`examples/digit_7.png`](examples/digit_7.png)), black on white, not taken from MNIST:

```bash
python src/predict.py --image examples/digit_7.png
```

![Prediction example](results/prediction_example.png)

---

## Project Structure

```
mnist-image-classifier/
├── data/                 # downloaded automatically (git-ignored)
├── examples/
│   └── digit_7.png       # hand-drawn digit for trying predict.py
├── models/
│   └── model.pth         # checkpoint: weights + preprocessing flag
├── results/              # metrics (JSON) and figures used in this README
├── src/
│   ├── config.py         # paths and hyperparameters
│   ├── dataset.py        # MNIST datasets and train/validation split
│   ├── dataloader.py     # DataLoaders
│   ├── model.py          # MLP definition
│   ├── train.py          # training over several seeds
│   ├── evaluate.py       # learning curves, confusion matrix, errors
│   └── predict.py        # prediction on test images or your own image
├── tests/
│   └── test_model.py
├── LICENSE
├── pytest.ini
├── README.md
└── requirements.txt
```

## Technologies

Python · PyTorch · Torchvision · NumPy · Matplotlib · scikit-learn · pytest

---

## Next Steps

An MLP flattens the image and ignores its spatial structure, so it is sensitive to small shifts of the digit. The natural next step is a convolutional network. I took that step in [**cifar10-cnn**](https://github.com/Olivia029/cifar10-cnn), which applies a CNN to the more challenging CIFAR-10 dataset.

Other extensions within this project:

- Early stopping on validation loss, plus dropout or weight decay, to address the overfitting seen above
- Data augmentation (small rotations and shifts) to make predictions on custom images more robust

## What I Learned

- Loading datasets with Torchvision and creating train/validation/test splits
- Building mini-batches with `DataLoader`
- Implementing a neural network in PyTorch with `nn.Module`
- Writing a training loop with backpropagation and evaluating without leaking test information
- Reporting results over several seeds instead of relying on a single run
- Reading learning curves to detect the onset of overfitting
- Understanding logits, softmax, `CrossEntropyLoss` and why softmax scores are not calibrated probabilities

## License

[MIT](LICENSE)
