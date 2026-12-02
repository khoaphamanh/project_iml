"""MVTec AD hazelnut dataset that returns (image, defect mask, class label)."""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


class MultiTaskDataset(Dataset):
    """Dataset for joint defect classification and defect-mask reconstruction.

    Expected layout, where each sub-folder name is a class::

        image_root/<class>/<name>.png
        ground_truth_root/<class>/<name>_mask.png

    Note: the class name and module path must stay unchanged because the
    shipped checkpoints pickle instances of this class.

    Args:
        image_root: Folder with one sub-folder of images per class.
        ground_truth_root: Folder with the matching binary defect masks.
        transform: Joint transform called as ``transform(image, mask)`` so random
            augmentations stay aligned. It must return float tensors in [0, 1],
            e.g. a ``torchvision.transforms.v2`` pipeline ending in ``ToDtype``.
    """

    def __init__(self, image_root, ground_truth_root, transform):
        self.image_root = Path(image_root)
        self.mask_root = Path(ground_truth_root)
        self.transform = transform

        # image files, skipping hidden files such as .DS_Store
        self.image_paths = sorted(
            p for p in self.image_root.glob("*/*.*") if not p.name.startswith(".")
        )

        self.classes = sorted(d.name for d in self.image_root.iterdir() if d.is_dir())
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.idx_to_class = {i: name for name, i in self.class_to_idx.items()}
        self.targets = [self.class_to_idx[p.parent.name] for p in self.image_paths]

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        """Return ``(image, mask, label)``.

        Returns:
            image: (3, H, W) float tensor in [0, 1].
            mask: (1, H, W) float tensor with values in {0, 1}.
            label: Scalar long tensor with the class index.
        """
        img_path = self.image_paths[idx]
        mask_path = (
            self.mask_root
            / img_path.parent.name
            / f"{img_path.stem}_mask{img_path.suffix}"
        )
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask file: {mask_path}")

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        image, mask = self.transform(image, mask)

        # resizing blurs the mask edges, so binarise it again
        mask = (mask > 0.5).float()
        label = torch.tensor(self.targets[idx], dtype=torch.long)
        return image, mask, label
