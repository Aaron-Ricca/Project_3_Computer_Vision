from architectures import FcnnClassifier
from training.common import run_training


def train_and_evaluate(
    config_path: str = "hyperparameters.yaml",
    tag: str = None,
) -> str:
    """Train FCNN model and save metrics. Returns output directory."""
    return run_training(FcnnClassifier, "FCNN", config_path=config_path, tag=tag)


if __name__ == "__main__":
    import sys
    tag = sys.argv[1] if len(sys.argv) > 1 else None
    train_and_evaluate(tag=tag)
