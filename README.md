# Project 3: Computer Vision

Initial scaffold for the CIFAR-10 course project.

## Setup

The project is set up for a standard Python workflow with a reproducible dependency manifest.
If you use `uv`, install the environment with:

```bash
uv sync
```

If you prefer `pip`, install the runtime dependencies with:

```bash
pip install -r requirements.txt
```

## Layout

- `src/architectures`: Model architecture package.
- `src/architectures/cnn.py`: CNN model definition.
- `src/architectures/fcnn.py`: FCNN model definition.
- `src/training/train_cnn.py`: CNN training entry point.
- `src/training/train_fcnn.py`: FCNN training entry point.
- `src/training/common.py`: Shared training helpers.
- `data`: Local dataset storage.
- `models`: Saved checkpoints and exported weights.
- `logs`: Training logs and TensorBoard runs.

## Run Split Baselines

Use these commands once dependencies are installed:

```bash
PYTHONPATH=src python -m training.train_fcnn
PYTHONPATH=src python -m training.train_cnn
```

## Docker

Build the image:

```bash
docker build -t project3 .
```

Run with GPU support:

```bash
docker run --rm -it --gpus all -v "$PWD":/workspace project3 python -m training.train_cnn
```

Run FCNN baseline in the same container:

```bash
docker run --rm -it --gpus all -v "$PWD":/workspace project3 python -m training.train_fcnn
```

Run CNN baseline in the same container:

```bash
docker run --rm -it --gpus all -v "$PWD":/workspace project3 python -m training.train_cnn
```
