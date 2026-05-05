import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import torch

from architectures import CnnClassifier, FcnnClassifier
from training.common import default_device, evaluate, get_cifar10_loaders


def load_metrics(results_dir: str) -> dict:
    """Load metrics from results directory."""
    with open(Path(results_dir) / "metrics.json") as f:
        return json.load(f)


def find_model_runs(
    results_base: str = "results",
    model_type: str = None,
) -> List[Tuple[str, str]]:
    """Find all model runs in results directory.
    
    Returns list of (run_dir, model_type) tuples.
    """
    base_path = Path(results_base)
    if not base_path.exists():
        return []
    
    runs = []
    for run_dir in sorted(base_path.iterdir()):
        if not run_dir.is_dir() or run_dir.name == ".gitkeep":
            continue
        
        metrics_file = run_dir / "metrics.json"
        if not metrics_file.exists():
            continue
        
        # Extract model type from directory name
        if run_dir.name.startswith("cnn"):
            m_type = "cnn"
        elif run_dir.name.startswith("fcnn"):
            m_type = "fcnn"
        else:
            continue
        
        if model_type is None or m_type == model_type:
            runs.append((str(run_dir), m_type))
    
    return runs


def get_latest_run(
    results_base: str = "results",
    model_type: str = None,
) -> str:
    """Get the latest run directory for a model type."""
    runs = find_model_runs(results_base, model_type)
    if not runs:
        raise ValueError(f"No runs found for model_type={model_type}")
    return runs[-1][0]


def generate_single_model_report(
    model_type: str = "cnn",
    results_base: str = "results",
    output_file: str = None,
) -> None:
    """Generate report for a single model type (latest run only)."""
    run_dir = get_latest_run(results_base, model_type)
    metrics = load_metrics(run_dir)
    
    if output_file is None:
        output_file = f"results/{model_type}_REPORT.md"
    
    output_dir = Path(output_file).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report = f"""# {model_type.upper()} Training Report

**Run Directory**: {run_dir}
**Timestamp**: {metrics.get('timestamp', 'N/A')}
**Tag**: {metrics.get('tag', 'None')}

## Model Configuration

| Metric | Value |
|--------|-------|
| Parameters | {metrics['parameters']:,} |
| Device | {metrics['device']} |
| Total Training Time | {metrics['total_time']:.2f}s |

## Training Configuration

| Setting | Value |
|---------|-------|
| Epochs | {metrics['config']['epochs']} |
| Batch Size | {metrics['config']['batch_size']} |
| Learning Rate | {metrics['config']['learning_rate']} |

## Results

| Metric | Value |
|--------|-------|
| Initial Train Loss | {metrics['train_loss'][0]:.4f} |
| Final Train Loss | {metrics['train_loss'][-1]:.4f} |
| Initial Test Accuracy | {metrics['test_accuracy'][0]:.4f} |
| Final Test Accuracy | {metrics['test_accuracy'][-1]:.4f} |
| Final Test Loss | {metrics['test_loss'][-1]:.4f} |

## Loss Curve

Train loss progression over {len(metrics['train_loss'])} epochs.
"""
    
    with open(output_file, "w") as f:
        f.write(report)
    
    print(f"Saved report: {output_file}")


def generate_comparison_report(
    cnn_run: str = None,
    fcnn_run: str = None,
    results_base: str = "results",
    output_file: str = "results/COMPARISON.md",
) -> None:
    """Generate comparison report between CNN and FCNN (latest or specified runs).
    
    Args:
        cnn_run: Specific CNN run directory (uses latest if None)
        fcnn_run: Specific FCNN run directory (uses latest if None)
    """
    device = default_device()
    
    # Get run directories
    if cnn_run is None:
        cnn_run = get_latest_run(results_base, "cnn")
    if fcnn_run is None:
        fcnn_run = get_latest_run(results_base, "fcnn")
    
    print(f"Comparing:")
    print(f"  CNN:  {cnn_run}")
    print(f"  FCNN: {fcnn_run}")
    
    # Load metrics
    cnn_metrics = load_metrics(cnn_run)
    fcnn_metrics = load_metrics(fcnn_run)
    
    # Load models and evaluate
    _, test_loader = get_cifar10_loaders()
    
    cnn_model = CnnClassifier().to(device)
    cnn_model.load_state_dict(torch.load(Path(cnn_run) / "model.pth", map_location=device))
    cnn_test_acc, cnn_test_loss = evaluate(cnn_model, test_loader, device)
    
    fcnn_model = FcnnClassifier().to(device)
    fcnn_model.load_state_dict(torch.load(Path(fcnn_run) / "model.pth", map_location=device))
    fcnn_test_acc, fcnn_test_loss = evaluate(fcnn_model, test_loader, device)
    
    # Generate plots
    output_dir = Path(output_file).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curves
    axes[0].plot(cnn_metrics["train_loss"], label="CNN Train", linewidth=2)
    axes[0].plot(fcnn_metrics["train_loss"], label="FCNN Train", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[1].plot(cnn_metrics["test_accuracy"], label="CNN Test", linewidth=2)
    axes[1].plot(fcnn_metrics["test_accuracy"], label="FCNN Test", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Test Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "comparison.png", dpi=150, bbox_inches="tight")
    print(f"Saved plot: {output_dir / 'comparison.png'}")
    
    # Generate markdown report
    report = f"""# CNN vs FCNN Comparison Report

**Generated**: {cnn_metrics.get('timestamp', 'N/A')} (CNN) vs {fcnn_metrics.get('timestamp', 'N/A')} (FCNN)

**CNN Run**: {cnn_run}  
**FCNN Run**: {fcnn_run}

## Model Comparison

| Metric | CNN | FCNN |
|--------|-----|------|
| Parameters | {cnn_metrics['parameters']:,} | {fcnn_metrics['parameters']:,} |
| Training Time (s) | {cnn_metrics['total_time']:.2f} | {fcnn_metrics['total_time']:.2f} |
| Final Train Loss | {cnn_metrics['train_loss'][-1]:.4f} | {fcnn_metrics['train_loss'][-1]:.4f} |
| Final Test Loss | {cnn_metrics['test_loss'][-1]:.4f} | {fcnn_metrics['test_loss'][-1]:.4f} |
| Final Test Accuracy | {cnn_metrics['test_accuracy'][-1]:.4f} | {fcnn_metrics['test_accuracy'][-1]:.4f} |
| **Final Eval Test Acc** | **{cnn_test_acc:.4f}** | **{fcnn_test_acc:.4f}** |

## Learning Dynamics

### Training Loss Progression
- **CNN**: {cnn_metrics['train_loss'][0]:.4f} → {cnn_metrics['train_loss'][-1]:.4f}
- **FCNN**: {fcnn_metrics['train_loss'][0]:.4f} → {fcnn_metrics['train_loss'][-1]:.4f}

### Test Accuracy Progression
- **CNN**: {cnn_metrics['test_accuracy'][0]:.4f} → {cnn_metrics['test_accuracy'][-1]:.4f}
- **FCNN**: {fcnn_metrics['test_accuracy'][0]:.4f} → {fcnn_metrics['test_accuracy'][-1]:.4f}

## Key Findings

### Model Complexity
- CNN has **{cnn_metrics['parameters']:,}** parameters
- FCNN has **{fcnn_metrics['parameters']:,}** parameters
- CNN is **{fcnn_metrics['parameters'] / cnn_metrics['parameters']:.1f}x smaller**

### Training Efficiency
- CNN training time: **{cnn_metrics['total_time']:.2f}s**
- FCNN training time: **{fcnn_metrics['total_time']:.2f}s**
- Ratio: **{fcnn_metrics['total_time'] / cnn_metrics['total_time']:.2f}x**

### Final Performance
- CNN test accuracy: **{cnn_test_acc:.2%}**
- FCNN test accuracy: **{fcnn_test_acc:.2%}**
- **Winner: {'CNN' if cnn_test_acc > fcnn_test_acc else 'FCNN'} (+{abs(cnn_test_acc - fcnn_test_acc):.2%})**

## Visualization

![Comparison Plot](comparison.png)

## Configuration

### CNN
- Device: {cnn_metrics['device']}
- Epochs: {cnn_metrics['config']['epochs']}
- Batch Size: {cnn_metrics['config']['batch_size']}
- Learning Rate: {cnn_metrics['config']['learning_rate']}
- Tag: {cnn_metrics.get('tag', 'None')}

### FCNN
- Device: {fcnn_metrics['device']}
- Epochs: {fcnn_metrics['config']['epochs']}
- Batch Size: {fcnn_metrics['config']['batch_size']}
- Learning Rate: {fcnn_metrics['config']['learning_rate']}
- Tag: {fcnn_metrics.get('tag', 'None')}

## Conclusion

The CNN architecture achieved **{cnn_test_acc:.2%}** accuracy with **{cnn_metrics['parameters']:,}** parameters, while the FCNN achieved **{fcnn_test_acc:.2%}** accuracy with **{fcnn_metrics['parameters']:,}** parameters.

CNN is more parameter-efficient and designed for spatial feature extraction, while FCNN requires more parameters to achieve similar performance due to its fully-connected nature.
"""
    
    with open(output_file, "w") as f:
        f.write(report)
    
    print(f"Saved report: {output_file}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        # List all available runs
        runs = find_model_runs()
        if not runs:
            print("No runs found.")
        else:
            print("Available runs:")
            for run_dir, m_type in runs:
                metrics = load_metrics(run_dir)
                print(f"  {m_type.upper():5} | {run_dir:50} | Acc: {metrics['test_accuracy'][-1]:.4f}")
    else:
        # Generate comparison report
        generate_comparison_report()
