from model import NeuralNetwork
from dataloader import train_loader, test_loader

import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = NeuralNetwork().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

num_epochs = 10


for epoch in range(num_epochs):

    # ---------- TRAINING ----------

    model.train() 

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    # ---------- EVALUATION ----------

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, dim=1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Loss: {avg_loss:.4f} | "
        f"Test Accuracy: {accuracy:.2f}%"
    )

torch.save(model.state_dict(), "models/model.pth")

"""
======================== TRAINING RESULTS ========================

Dataset:
- Training samples: 60,000
- Test samples: 10,000
- Batch size: 64

Training Summary:
The model shows a stable learning process throughout the 10 epochs.
The training loss decreases consistently from 0.3293 to 0.0212,
indicating that the network successfully learns meaningful features
from the MNIST digit dataset.

The test accuracy rapidly reaches approximately 95% after the first
epoch and gradually improves until stabilizing around 97.8%.

Although small fluctuations appear between some epochs (for example,
between epochs 6 and 9), they are expected due to the stochastic nature
of mini-batch gradient descent and data shuffling.

Final Results:
- Final Training Loss: 0.0212
- Final Test Accuracy: 97.78%

Overall, the model demonstrates good generalization performance,
correctly classifying nearly 98% of previously unseen handwritten digits.
"""