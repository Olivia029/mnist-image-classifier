from torchvision import datasets
from torchvision.transforms.functional import to_tensor

train_dataset = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=to_tensor
)

test_dataset = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=to_tensor
)
