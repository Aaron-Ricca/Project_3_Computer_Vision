import json
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from architectures import FcnnClassifier
from training.common import (
    count_parameters,
    default_device,
    evaluate,
    get_cifar10_loaders,
    save_metrics,
    train_one_epoch,
)


def load_config(config_path: str = "hyperparameters.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def train_and_evaluate(
    config_path: str = "hyperparameters.yaml",
    tag: str = None,
) -> str:
    """Train FCNN model and save metrics. Returns output directory."""
    config = load_config(config_path)
    
    # Extract training config
    train_cfg = config["training"]
    epochs = train_cfg["epochs"]
    batch_size = train_cfg["batch_size"]
    learning_rate = train_cfg["learning_rate"]
    
    # Determine device
    if train_cfg["device"] == "auto":
        device = default_device()
    else:
        device = torch.device(train_cfg["device"])
    
    model = FcnnClassifier().to(device)
    
    # Get data
    train_loader, test_loader = get_cifar10_loaders(batch_size=batch_size)
    
    # Setup training
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if config["output"].get("timestamp_results"):
        output_dir = f"{config['output']['results_dir']}/fcnn_{timestamp}"
        if tag:
            output_dir = f"{config['output']['results_dir']}/fcnn_{tag}_{timestamp}"
    else:
        output_dir = f"{config['output']['results_dir']}/fcnn"
        if tag:
            output_dir = f"{config['output']['results_dir']}/fcnn_{tag}"
    
    # Track metrics
    metrics = {
        "model": "FCNN",
        "timestamp": timestamp,
        "tag": tag,
        "device": str(device),
        "parameters": count_parameters(model),
        "config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
        },
        "train_loss": [],
        "test_accuracy": [],
        "test_loss": [],
    }
    
    print(f"Training FCNN on {device}")
    print(f"Parameters: {metrics['parameters']:,}")
    print(f"Output: {output_dir}")
    
    start_time = time.time()
    
    for epoch in range(epochs):
        # Train
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        
        # Evaluate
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
    
    # Save metrics and model
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if config["logging"]["save_metrics"]:
        save_metrics(metrics, output_path / "metrics.json")
    
    if config["logging"]["save_model"]:
        torch.save(model.state_dict(), output_path / "model.pth")
    
    # Save config used
    with open(output_path / "config.yaml", "w") as f:
        yaml.dump(config, f)
    
    print(f"\nTraining completed in {total_time:.2f}s")
    print(f"Results saved to {output_dir}")
    
    return output_dir


if __name__ == "__main__":
    import sys
    tag = sys.argv[1] if len(sys.argv) > 1 else None
    train_and_evaluate(tag=tag)
