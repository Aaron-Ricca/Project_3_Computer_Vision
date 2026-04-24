import torch
from torch import nn

from architectures import FcnnClassifier
from training.common import default_device, example_batch


def run_one_step() -> float:
    device = default_device()
    model = FcnnClassifier().to(device)
    x, y = example_batch()
    x, y = x.to(device), y.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    optimizer.zero_grad()
    logits = model(x)
    loss = loss_fn(logits, y)
    loss.backward()
    optimizer.step()
    return float(loss.item())


if __name__ == "__main__":
    print(f"FCNN warmup loss: {run_one_step():.4f}")
