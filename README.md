# MNIST Image Classifier using PyTorch

## Project Overview

This project implements a fully connected neural network (Multi-Layer Perceptron) using **PyTorch** to classify handwritten digits from the MNIST dataset.

The objective of this project is to understand the complete deep learning workflow, including:

- Dataset loading
- Data preprocessing
- Mini-batch creation with DataLoader
- Neural network implementation
- Model training
- Performance evaluation
- Model serialization
- Prediction on unseen images

This project was developed as a learning exercise to gain practical experience with PyTorch and the fundamental concepts behind supervised image classification.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Olivia029/mnist-image-classifier.git
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the training script:

```bash
python src/train.py
```

---

## Dataset

The project uses the **MNIST** handwritten digit dataset.

Dataset characteristics:

- 60.000 training images
- 10.000 test images
- Image size: 28 × 28 pixels
- Grayscale images (1 channel)
- 10 output classes (digits from 0 to 9)

Each image is converted into a tensor before being fed into the neural network.

---

## Model Architecture

The implemented model is a simple feed-forward neural network composed of three fully connected layers.

Input:

784 neurons (28 × 28 pixels)

Flatten
   ↓

Hidden layers:

- Linear(784 → 128)
- ReLU
- Linear(128 → 64)
- ReLU

Output:

- Linear(64 → 10)

The final layer outputs **logits**, which are passed directly to `CrossEntropyLoss`.

No Softmax layer is included because `CrossEntropyLoss` internally applies the required normalization.

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Epochs | 10 |
| Batch Size | 64 |

Mini-batch training is used to improve computational efficiency and produce more frequent weight updates during optimization.

The training dataset is shuffled at every epoch to avoid learning patterns related to sample ordering.

---

## Results

Training progression:

| Epoch | Loss | Test Accuracy |
|------:|------:|--------------:|
| 1 | 0.3293 | 94.98% |
| 2 | 0.1366 | 96.51% |
| 3 | 0.0921 | 97.24% |
| 4 | 0.0703 | 97.37% |
| 5 | 0.0566 | 97.45% |
| 6 | 0.0447 | 97.58% |
| 7 | 0.0353 | 97.32% |
| 8 | 0.0304 | 97.79% |
| 9 | 0.0239 | 97.68% |
| 10 | 0.0212 | **97.78%** |

### Discussion

The training loss decreases consistently during optimization, indicating that the model successfully learns increasingly informative representations of the input images.

The test accuracy improves rapidly during the first epochs and stabilizes around **98%**, suggesting that the model generalizes well to unseen handwritten digits.

Small fluctuations in accuracy are expected because the model is trained using stochastic mini-batch gradient descent with shuffled batches at every epoch.

---

## Project Structure

```
mnist-image-classifier/
│
├── data/ (after running the code for the first time)
├── models/
│   └── model.pth
│
├── src/
│   ├── dataset.py
│   ├── dataloader.py
│   ├── model.py
│   └── train.py
|   └── predict.py
|
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Technologies

- Python
- PyTorch
- Torchvision

---

## Future Improvements

Possible extensions of this project include:

- Convolutional Neural Networks (CNNs)
- Data augmentation
- Learning rate scheduling
- Early stopping
- Hyperparameter tuning
- Confusion matrix visualization
- TensorBoard integration

---

## What I Learned

During this project I learned how to:

- Load datasets using Torchvision.
- Create mini-batches with DataLoader.
- Design a neural network from scratch.
- Train a model using backpropagation.
- Evaluate classification performance.
- Save trained model parameters.
- Understand the role of logits, activation functions, and CrossEntropyLoss.

This project serves as a solid introduction to deep learning with PyTorch and provides a foundation for more advanced computer vision models.