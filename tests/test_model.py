import pytest
import torch

import config
from model import NeuralNetwork
from predict import load_model


def test_output_shape():
    model = NeuralNetwork()
    x = torch.randn(8, 1, 28, 28)
    assert model(x).shape == (8, 10)


@pytest.mark.skipif(not config.CHECKPOINT_PATH.exists(), reason="no trained checkpoint")
def test_checkpoint_loads():
    model, normalize = load_model(config.CHECKPOINT_PATH, torch.device("cpu"))
    assert isinstance(normalize, bool)
    with torch.no_grad():
        assert model(torch.zeros(1, 1, 28, 28)).shape == (1, 10)
