import random

import torch
import matplotlib.pyplot as plt

from model import NeuralNetwork
from dataset import test_dataset

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained model
model = NeuralNetwork().to(device)
model.load_state_dict(torch.load("models/model.pth", map_location=device))
model.eval()

# Select a random image from the test dataset
index = random.randint(0, len(test_dataset) - 1)
image, label = test_dataset[index]

# Add batch dimension
image = image.unsqueeze(0).to(device)

# Prediction
with torch.no_grad():
    outputs = model(image)
    _, prediction = torch.max(outputs, dim=1)

# Display image
plt.imshow(image.squeeze().cpu(), cmap="gray")
plt.title(
    f"Prediction: {prediction.item()} | Ground Truth: {label}",
    fontsize=14
)
plt.axis("off")
plt.show()