# CNN vs FCNN Comparison

Reproducible PyTorch project comparing Convolutional Neural Networks (CNN) vs Fully Connected Neural Networks (FCNN) on CIFAR-10, with support for versioning and tracking model iterations.

## Setup

Install dependencies:
```bash
pip install -r requirements.txt
# OR using uv (recommended for reproducibility)
uv sync
```

## Hyperparameters

All training hyperparameters are stored in [hyperparameters.yaml](hyperparameters.yaml). Edit this file to adjust:

- **Training**: epochs, batch size, learning rate, device
- **Data**: dataset, normalization
- **Model Architecture**: layers, hidden dims, dropout
- **Logging**: what to save (metrics, models)
- **Output**: results directory, timestamp versioning

## Quick Start

### Train with Default Config

Train both models using the hyperparameters in `hyperparameters.yaml`:

```bash
# Train FCNN (saves to results/fcnn_YYYYMMDD_HHMMSS/)
uv run -m training.train_fcnn

# Train CNN (saves to results/cnn_YYYYMMDD_HHMMSS/)
uv run -m training.train_cnn
```

### Train with Version Tags

Tag your runs to identify model versions (e.g., "v1", "baseline", "with_augmentation"):

```bash
# Train FCNN v1
uv run -m training.train_fcnn v1

# Train CNN v1
uv run -m training.train_cnn v1
```

Results are saved to: `results/fcnn_v1_YYYYMMDD_HHMMSS/` and `results/cnn_v1_YYYYMMDD_HHMMSS/`

### Generate Comparison Reports

Compare the latest trained models:

```bash
# Compare latest CNN vs FCNN
uv run -m training.compare
```

List all available runs:

```bash
uv run -m training.compare list
```

This generates:
- `results/COMPARISON.md` — Side-by-side metrics and analysis
- `results/comparison.png` — Visualization of learning curves

### Compare Specific Versions

Edit `compare.py` to specify exact runs:

```python
generate_comparison_report(
    cnn_run="results/cnn_v1_20260505_120000",
    fcnn_run="results/fcnn_v1_20260505_120000"
)
```

## Project Structure

```
src/
├── architectures/
│   ├── cnn.py          # Convolutional model
│   └── fcnn.py         # Fully connected model
└── training/
    ├── train_cnn.py    # CNN training script
    ├── train_fcnn.py   # FCNN training script
    ├── compare.py      # Comparison & report generation
    └── common.py       # Shared utilities

hyperparameters.yaml   # All training config
data/                  # CIFAR-10 dataset (auto-downloaded)
models/                # Legacy checkpoint storage
logs/                  # TensorBoard logs
results/               # Training results organized by run
  ├── cnn_20260505_120000/          # Latest CNN run
  │   ├── metrics.json              # Training metrics
  │   ├── model.pth                 # Trained weights
  │   └── config.yaml               # Config used for this run
  ├── cnn_v1_20260505_113000/       # Tagged CNN v1
  ├── fcnn_20260505_120100/         # Latest FCNN run
  ├── fcnn_v1_20260505_113100/      # Tagged FCNN v1
  ├── COMPARISON.md                 # Latest comparison report
  └── comparison.png                # Latest comparison plot
```

## Versioning & Version Control

Each training run creates a timestamped directory with its own metrics and config:

- **Timestamp Tracking**: Every run is automatically dated (`YYYYMMDD_HHMMSS`)
- **Version Tags**: Optionally tag runs (e.g., `cnn_baseline_...`, `fcnn_with_dropout_...`)
- **Config Logging**: Each run saves its `config.yaml` for reproducibility
- **Results Isolation**: Different hyperparameter sets don't overwrite each other

### Workflow Example

```bash
# Experiment 1: baseline
uv run -m training.train_fcnn baseline
uv run -m training.train_cnn baseline
uv run -m training.compare

# Experiment 2: higher learning rate
vi hyperparameters.yaml  # Change learning_rate to 0.01
uv run -m training.train_fcnn high_lr
uv run -m training.train_cnn high_lr
uv run -m training.compare

# Experiment 3: more epochs
vi hyperparameters.yaml  # Change epochs to 20
uv run -m training.train_fcnn more_epochs
uv run -m training.train_cnn more_epochs
uv run -m training.compare

# List all runs
uv run -m training.compare list
```

## Training Details

Both training scripts:
- Load CIFAR-10 dataset automatically
- Train for configurable epochs (default: 10)
- Save metrics to `{run_dir}/metrics.json`
- Save trained model to `{run_dir}/model.pth`
- Save config to `{run_dir}/config.yaml` (for reproducibility)
- Track: training loss, test accuracy, test loss per epoch

## Comparison Report

The comparison script generates a markdown report with:
- **Model Metrics**: Parameters count, training time, final accuracy
- **Learning Dynamics**: Loss and accuracy progression per epoch
- **Key Findings**: Performance summary, efficiency metrics, winner
- **Visualization**: Learning curve plots (PNG)
- **Reproducibility**: Run directory paths and configs used

View the report:
```bash
cat results/COMPARISON.md
```

## Remote Access via Tailscale

To compare models remotely via Tailscale SSH:

```bash
# On your local machine, get Tailscale IP
tailscale ip -4

# SSH into remote machine via Tailscale
ssh user@<tailscale-ip>

# Run training from there
cd project_3_computer_vision
uv sync

# Train with version tag
uv run -m training.train_fcnn v1
uv run -m training.train_cnn v1

# Generate comparison
uv run -m training.compare
cat results/COMPARISON.md
```

## Batch Training

Train multiple configurations in sequence:

```bash
#!/bin/bash
# experiments.sh

configs=("baseline" "high_lr" "more_epochs")

for config in "${configs[@]}"; do
    echo "=== Training $config ==="
    uv run -m training.train_fcnn "$config"
    uv run -m training.train_cnn "$config"
    uv run -m training.compare
done
```

Run with:
```bash
bash experiments.sh
```

```bash
# Get an auth key from https://login.tailscale.com/admin/settings/keys
export TS_AUTHKEY="tskey-..."
sudo tailscale up --authkey=$TS_AUTHKEY --hostname=project3-dev
```

Get your Tailscale IP:
```bash
tailscale ip -4
```

#### 6. Connect via SSH

Test the connection:
```bash
ssh -i ~/.ssh/project3_key appuser@<TAILSCALE_IP>
```

#### 7. Set Up SSH Config (Optional)

Create/edit `~/.ssh/config`:
```
Host project3-tailscale
    HostName <YOUR_TAILSCALE_IP>
    User appuser
    IdentityFile ~/.ssh/project3_key
    AddKeysToAgent yes
    LocalForward 6006 127.0.0.1:6006
    LocalForward 8888 127.0.0.1:8888
```

Then connect with:
```bash
ssh project3-tailscale
```

### Running Training Remotely

```bash
ssh -i ~/.ssh/project3_key appuser@<TAILSCALE_IP> \
    "cd /workspace && python -m training.train_cnn"
```

### Monitoring

**TensorBoard** (via SSH port forward):
```bash
# Start on remote machine
ssh project3-tailscale tensorboard --logdir /workspace/logs --host 0.0.0.0 --port 6006

# Access locally at http://localhost:6006
```

## Development

Run tests:
```bash
pytest tests/
```

## Notes

- The project uses `pyproject.toml` as the primary dependency manifest
- `requirements.txt` is kept for compatibility
- GPU support depends on your environment (CUDA/PyTorch versions)
