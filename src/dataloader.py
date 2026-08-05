from torch.utils.data import DataLoader
from dataset import train_dataset, test_dataset

batch_size = 64

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)

print("Train images:", len(train_dataset))
print("Test images:", len(test_dataset))
print("Train batches:", len(train_loader))
print("Test batches:", len(test_loader))