import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def load_config(config_path: str = "hyperparameters.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cifar10_transform(normalize: bool = True) -> transforms.Compose:
    """Build the shared CIFAR-10 preprocessing pipeline."""
    transform_steps = [transforms.ToTensor()]
    if normalize:
        transform_steps.append(transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD))
    return transforms.Compose(transform_steps)


def get_cifar10_loaders(
    batch_size: int = 32,
    data_path: str = "data",
    split: float = 1.0,
    normalize: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """Load CIFAR-10 train and test datasets."""
    transform = get_cifar10_transform(normalize=normalize)

    train_dataset = datasets.CIFAR10(
        root=data_path, train=True, download=True, transform=transform
    )
    test_dataset = datasets.CIFAR10(
        root=data_path, train=False, download=True, transform=transform
    )

    if 0.0 < split < 1.0:
        train_size = max(1, int(len(train_dataset) * split))
        remainder_size = len(train_dataset) - train_size
        split_generator = torch.Generator().manual_seed(seed)
        train_dataset, _ = random_split(
            train_dataset,
            [train_size, remainder_size],
            generator=split_generator,
        )

    loader_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


def build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    learning_rate: float,
) -> torch.optim.Optimizer:
    """Create the configured optimizer for a model."""
    optimizer_name = optimizer_name.lower()
    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate)
    if optimizer_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for one epoch and return average loss."""
    model.train()
    total_loss = 0.0
    
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * x.size(0)
    
    return total_loss / len(train_loader.dataset)


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model and return accuracy and loss."""
    model.eval()
    correct = 0
    total_loss = 0.0
    loss_fn = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            
            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
    
    accuracy = correct / len(data_loader.dataset)
    avg_loss = total_loss / len(data_loader.dataset)
    
    return accuracy, avg_loss


def save_metrics(metrics: dict, output_path: Path) -> None:
    """Save training metrics to JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def resolve_output_dir(
    results_dir: str,
    model_name: str,
    timestamp_results: bool,
    tag: str | None,
) -> str:
    """Create a stable results directory name for a run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = model_name.lower()
    if timestamp_results:
        if tag:
            return f"{results_dir}/{model_slug}_{tag}_{timestamp}"
        return f"{results_dir}/{model_slug}_{timestamp}"
    if tag:
        return f"{results_dir}/{model_slug}_{tag}"
    return f"{results_dir}/{model_slug}"


def run_training(
    model_factory: Callable[[], nn.Module],
    model_name: str,
    config_path: str = "hyperparameters.yaml",
    tag: str | None = None,
) -> str:
    """Train, evaluate, and persist a model using the shared pipeline."""
    config = load_config(config_path)

    train_cfg = config["training"]
    data_cfg = config.get("data", {})
    logging_cfg = config["logging"]
    output_cfg = config["output"]

    epochs = train_cfg["epochs"]
    batch_size = train_cfg["batch_size"]
    learning_rate = train_cfg["learning_rate"]
    optimizer_name = train_cfg.get("optimizer", "adam")
    seed = int(train_cfg.get("seed", data_cfg.get("seed", 42)))

    set_seed(seed)

    if train_cfg["device"] == "auto":
        device = default_device()
    else:
        device = torch.device(train_cfg["device"])

    model = model_factory().to(device)

    train_loader, test_loader = get_cifar10_loaders(
        batch_size=batch_size,
        data_path=data_cfg.get("data_path", "data"),
        split=float(data_cfg.get("split", 1.0)),
        normalize=bool(data_cfg.get("normalize", True)),
        seed=seed,
    )

    optimizer = build_optimizer(model, optimizer_name, learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = resolve_output_dir(
        results_dir=output_cfg["results_dir"],
        model_name=model_name,
        timestamp_results=bool(output_cfg.get("timestamp_results", True)),
        tag=tag,
    )

    metrics = {
        "model": model_name,
        "timestamp": timestamp,
        "tag": tag,
        "device": str(device),
        "seed": seed,
        "parameters": count_parameters(model),
        "config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "optimizer": optimizer_name,
            "data_split": float(data_cfg.get("split", 1.0)),
            "normalize": bool(data_cfg.get("normalize", True)),
        },
        "train_loss": [],
        "test_accuracy": [],
        "test_loss": [],
    }

    print(f"Training {model_name} on {device}")
    print(f"Parameters: {metrics['parameters']:,}")
    print(f"Output: {output_dir}")

    start_time = time.time()

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        test_acc, test_loss = evaluate(model, test_loader, device)

        metrics["train_loss"].append(float(train_loss))
        metrics["test_accuracy"].append(float(test_acc))
        metrics["test_loss"].append(float(test_loss))

        print(
            f"Epoch {epoch + 1:2d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Test Acc: {test_acc:.4f} | "
            f"Test Loss: {test_loss:.4f}"
        )

    total_time = time.time() - start_time
    metrics["total_time"] = total_time

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if logging_cfg["save_metrics"]:
        save_metrics(metrics, output_path / "metrics.json")

    if logging_cfg["save_model"]:
        torch.save(model.state_dict(), output_path / "model.pth")

    with open(output_path / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print(f"\nTraining completed in {total_time:.2f}s")
    print(f"Results saved to {output_dir}")

    return output_dir
