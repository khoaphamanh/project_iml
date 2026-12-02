"""Experiment configuration: hyperparameters, file paths and seeding."""

import os
import random

import numpy as np
import torch

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Legacy part of the checkpoint file name, kept so the shipped checkpoints are still found.
LEGACY_CHECKPOINT_TAG = "True_0_0.5"


class Config:
    """Hyperparameters and file paths for one experiment run (one seed).

    Creating a config also creates the output folders and points the torch hub
    cache to ``mvt/torch_cache`` so the ImageNet weights shipped with the
    repository are reused.

    Args:
        seed: Random seed. It is also part of the checkpoint and result file names.
        epochs: Number of training epochs.
        num_workers: Number of DataLoader worker processes.
        data_dir: Folder that holds (or will receive) ``MVTec_dataset``.
            ``None`` uses ``<project>/data``.
        output_dir: Root folder for checkpoints, results and figures. ``None``
            keeps the default locations inside the repository.
    """

    def __init__(
        self,
        seed: int = 42,
        epochs: int = 30,
        num_workers: int = 4,
        data_dir: str | None = None,
        output_dir: str | None = None,
    ):
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_workers = num_workers

        # training hyperparameters
        self.batch_size = 32
        self.learning_rate = 0.001
        self.epochs = epochs
        self.beta = 1  # weight of the mask reconstruction loss
        self.decoder_base_channels = 16  # width of the first decoder stage
        # EfficientNet-B0 has 9 stages, so the whole encoder is fine-tuned
        self.n_trainable_blocks = 9

        # dataset
        self.data_dir = data_dir or os.path.join(PROJECT_DIR, "data")
        self.dataset_dir = os.path.join(self.data_dir, "MVTec_dataset")
        self.dataset_url = (
            "https://seafile.cloud.uni-hannover.de/f/d007fcef288648378676/?dl=1"
        )

        # cache for the ImageNet weights of EfficientNet-B0
        self.torch_cache_dir = os.path.join(PROJECT_DIR, "mvt", "torch_cache")
        os.makedirs(self.torch_cache_dir, exist_ok=True)
        torch.hub.set_dir(self.torch_cache_dir)

        # output folders
        model_root = output_dir or os.path.join(PROJECT_DIR, "mvt")
        plot_root = output_dir or os.path.join(PROJECT_DIR, "plot_results")
        self.checkpoint_dir = os.path.join(model_root, "pretrained_models")
        self.results_dir = os.path.join(plot_root, "results")
        self.visualize_dir = os.path.join(plot_root, "visualize")
        for folder in (self.checkpoint_dir, self.results_dir, self.visualize_dir):
            os.makedirs(folder, exist_ok=True)

        # output files of this seed
        checkpoint_name = (
            f"mvt_model_{seed}_{self.batch_size}_{self.learning_rate}_{epochs}"
            f"_{LEGACY_CHECKPOINT_TAG}_{self.beta}.pth"
        )
        self.path_checkpoint = os.path.join(self.checkpoint_dir, checkpoint_name)
        self.path_results = os.path.join(self.results_dir, f"results_{seed}.pkl")

    def figure_path(self, name: str, ext: str) -> str:
        """Return the path of figure ``name`` with extension ``ext`` (e.g. ``"svg"``)."""
        return os.path.join(self.visualize_dir, f"{name}.{ext}")


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
