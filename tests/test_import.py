import torch

from architectures import CnnClassifier, FcnnClassifier


def test_architecture_imports() -> None:
    assert CnnClassifier is not None
    assert FcnnClassifier is not None


def test_architectures_output_shape() -> None:
    x = torch.randn(4, 3, 32, 32)

    cnn = CnnClassifier(num_classes=10)
    fcnn = FcnnClassifier(num_classes=10)

    assert cnn(x).shape == (4, 10)
    assert fcnn(x).shape == (4, 10)
