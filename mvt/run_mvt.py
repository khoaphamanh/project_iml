"""Training, Top-K Overlap (TKO) evaluation and ranking of XAI methods for one seed.

TKO of a method on one image: take K = number of ground-truth defect pixels,
keep the K highest-attribution pixels of the explanation map and compute the
IoU between this Top-K mask and the ground-truth mask. Both masks have K
pixels, so the IoU grows with the number of overlapping pixels. The method
with the highest TKO ranks first on that image.
"""

import os
import pickle
import random
from dataclasses import dataclass

import numpy as np
import panel as pn
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader
from torchinfo import summary
from torchvision.transforms import v2

from .custom_dataset_mvt import MultiTaskDataset
from .custom_model_mvt import EfficientNetB0Autoencoder
from .get_explanations import (
    compute_integrated_gradients,
    compute_saliency_map,
    get_gradcam,
)

METHODS = ("GC", "SM", "IG")  # order used in every ranking and win-rate array
METHOD_NAMES = {"GC": "Grad-CAM", "SM": "Saliency Map", "IG": "Int. Gradients"}
GOOD_CLASS = "nut_good"  # defect-free class, excluded from the ranking
IMAGE_SIZE = 224


# ---------------------------------------------------------------------------
# Top-K Overlap metric and ranking
# ---------------------------------------------------------------------------


def topk_mask(expl: np.ndarray, k: int):
    """Keep the ``k`` highest-attribution pixels of an explanation map.

    Args:
        expl: (H, W) explanation map.
        k: Number of pixels to keep.

    Returns:
        values: (H, W) float32 map with the Top-K pixels at their value, others 0.
        mask: (H, W) uint8 map with 1 at the Top-K pixels.
    """
    flat = expl.reshape(-1).astype(np.float32)
    # argpartition finds the (unordered) top-k in O(N)
    idx = np.argpartition(flat, -k)[-k:] if k > 0 else np.array([], dtype=int)

    values = np.zeros_like(flat)
    values[idx] = flat[idx]
    mask = np.zeros(flat.shape, dtype=np.uint8)
    mask[idx] = 1
    return values.reshape(expl.shape), mask.reshape(expl.shape)


def iou_binary(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Return the IoU of two binary masks (1.0 if both are empty)."""
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum()) / float(union + eps)


def rank_methods(scores) -> list[int]:
    """Rank scores in descending order (1 = best); ties go to the earlier method."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks.tolist()


def win_rate(ranks) -> np.ndarray:
    """Return, per method, the fraction of images where it ranks first.

    Args:
        ranks: (N, len(METHODS)) ranks, one row per image.

    Returns:
        (len(METHODS),) win-rates; NaN if there are no images.
    """
    ranks = np.asarray(ranks)
    if ranks.size == 0:
        return np.full(len(METHODS), np.nan)
    return (ranks == 1).mean(axis=0)


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and ``random`` in a DataLoader worker from its torch seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


@dataclass
class SampleExplanation:
    """Explanations and TKO scores of one image. Maps are (H, W) in [0, 1]."""

    image: np.ndarray  # (H, W, 3) input image for display
    mask_true: np.ndarray  # ground-truth defect mask, uint8 {0, 1}
    mask_pred: np.ndarray  # reconstructed defect mask
    label: int  # true class index
    pred: int  # predicted class index
    prob: float  # softmax probability of the predicted class
    k: int  # number of ground-truth defect pixels
    maps: dict  # method -> explanation map
    topk_maps: dict  # method -> explanation map restricted to its Top-K pixels
    hits: dict  # method -> ground truth AND Top-K, uint8 {0, 1}
    tko: dict  # method -> Top-K Overlap (IoU of Top-K mask and ground truth)

    @property
    def ranks(self) -> list[int]:
        """Ranks of the methods in ``METHODS`` order (1 = highest TKO)."""
        return rank_methods([self.tko[m] for m in METHODS])


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------


class RunMVT:
    """Train the multitask model and rank XAI methods by Top-K Overlap for one seed.

    Args:
        config: Experiment configuration (see ``config.Config``).
    """

    def __init__(self, config):
        self.cf = config
        self.device = config.device

    # ----- data -----

    def load_datasets(self):
        """Return the ``(train, test)`` datasets.

        Both splits use resize, center crop and random flips; the flips
        therefore also apply at test time.
        """
        transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize(size=(256, 256)),
                v2.CenterCrop(size=(IMAGE_SIZE, IMAGE_SIZE)),
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomVerticalFlip(p=0.5),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )
        return tuple(
            MultiTaskDataset(
                image_root=os.path.join(self.cf.dataset_dir, split, "images"),
                ground_truth_root=os.path.join(
                    self.cf.dataset_dir, split, "ground_truth"
                ),
                transform=transform,
            )
            for split in ("train", "test")
        )

    def _make_loader(self, dataset: MultiTaskDataset, shuffle: bool) -> DataLoader:
        """Build a DataLoader whose shuffling and worker seeds follow the config seed."""
        return DataLoader(
            dataset=dataset,
            batch_size=self.cf.batch_size,
            shuffle=shuffle,
            num_workers=self.cf.num_workers,
            worker_init_fn=seed_worker,
            pin_memory=self.device.type == "cuda",
            persistent_workers=self.cf.num_workers > 0,
            generator=torch.Generator().manual_seed(self.cf.seed),
        )

    def _class_weighted_ce(self, dataset: MultiTaskDataset) -> nn.CrossEntropyLoss:
        """Return a cross-entropy loss weighted by inverse class frequency of ``dataset``."""
        y = np.asarray(dataset.targets)
        weights = compute_class_weight("balanced", classes=np.unique(y), y=y)
        weights = torch.tensor(weights, dtype=torch.float, device=self.device)
        return nn.CrossEntropyLoss(weight=weights)

    # ----- model -----

    def _build_model(
        self, num_classes: int, pretrained: bool = True
    ) -> EfficientNetB0Autoencoder:
        """Create an untrained model with the configured architecture."""
        return EfficientNetB0Autoencoder(
            num_classes=num_classes,
            decoder_base_channels=self.cf.decoder_base_channels,
            n_trainable_blocks=self.cf.n_trainable_blocks,
            pretrained=pretrained,
        )

    def _load_checkpoint(self) -> dict:
        """Load this seed's checkpoint (weights and per-epoch training curves)."""
        # weights_only=False: older checkpoints also pickle the dataset objects
        return torch.load(
            self.cf.path_checkpoint, map_location=self.device, weights_only=False
        )

    def load_model(self, checkpoint: dict | None = None) -> EfficientNetB0Autoencoder:
        """Load the trained model of this seed in eval mode.

        Args:
            checkpoint: Already loaded checkpoint; read from disk if ``None``.
        """
        checkpoint = checkpoint or self._load_checkpoint()
        state_dict = checkpoint["model_state_dict"]
        num_classes = state_dict["classifier.1.weight"].shape[0]

        # the encoder weights come from the checkpoint, so skip the ImageNet ones
        model = self._build_model(num_classes, pretrained=False)
        model.load_state_dict(state_dict)
        return model.to(self.device).eval()

    def ensure_trained_model(self) -> bool:
        """Train and save a model if this seed has no checkpoint.

        Returns:
            ``True`` if a model was trained, ``False`` if the checkpoint existed.
        """
        if os.path.exists(self.cf.path_checkpoint):
            return False
        self.train()
        return True

    # ----- training -----

    def _run_epoch(
        self, model, loader, loss_ce, loss_rec, optimizer=None, epoch=0, split="train"
    ):
        """Run one pass over ``loader``: train if an optimizer is given, else evaluate.

        Returns:
            Mean total, cross-entropy and reconstruction loss over the batches,
            and the balanced accuracy.
        """
        training = optimizer is not None
        model.train(training)
        sum_total = sum_ce = sum_rec = 0.0
        y_true, y_pred = [], []

        with torch.set_grad_enabled(training):
            for x, mask, label in loader:
                x, label = x.to(self.device), label.to(self.device)
                mask = mask.to(self.device)

                logits, mask_logits = model(x)
                batch_ce = loss_ce(logits, label)
                batch_rec = loss_rec(mask_logits, mask)
                batch_total = batch_ce + self.cf.beta * batch_rec

                if training:
                    optimizer.zero_grad()
                    batch_total.backward()
                    optimizer.step()

                sum_total += batch_total.item()
                sum_ce += batch_ce.item()
                sum_rec += batch_rec.item()
                y_true.extend(label.cpu().numpy())
                y_pred.extend(logits.argmax(dim=1).cpu().numpy())

        n_batches = len(loader)
        loss_total = sum_total / n_batches
        loss_ce_mean = sum_ce / n_batches
        loss_rec_mean = sum_rec / n_batches
        acc = balanced_accuracy_score(y_true, y_pred)

        print(
            f"Epoch {epoch + 1}/{self.cf.epochs} - {split} - loss: {loss_total:.4f} - "
            f"loss_ce: {loss_ce_mean:.4f} - loss_mse: {loss_rec_mean:.4f} - "
            f"balanced acc: {acc:.4f}"
        )
        print(confusion_matrix(y_true, y_pred))
        return loss_total, loss_ce_mean, loss_rec_mean, acc

    def train(self) -> None:
        """Train a new model and save its weights and per-epoch curves to the checkpoint.

        Loss: class-weighted cross-entropy + beta * MSE between the mask logits
        and the binary ground-truth mask.
        """
        dataset_train, dataset_test = self.load_datasets()
        loader_train = self._make_loader(dataset_train, shuffle=True)
        loader_test = self._make_loader(dataset_test, shuffle=False)

        num_classes = len(dataset_train.classes)
        model = self._build_model(num_classes).to(self.device)
        summary(
            model,
            input_size=(self.cf.batch_size, 3, IMAGE_SIZE, IMAGE_SIZE),
            col_names=(
                "input_size",
                "output_size",
                "num_params",
                "mult_adds",
                "trainable",
            ),
            verbose=1,
        )

        loss_ce = self._class_weighted_ce(dataset_train)
        loss_rec = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.cf.learning_rate)

        # per epoch: losses as [total, ce, mse] and balanced accuracy
        history = {
            "list_loss_train": [],
            "list_loss_test": [],
            "list_acc_train": [],
            "list_acc_test": [],
        }
        for epoch in range(self.cf.epochs):
            for split, loader, opt in (
                ("train", loader_train, optimizer),
                ("test", loader_test, None),
            ):
                *losses, acc = self._run_epoch(
                    model, loader, loss_ce, loss_rec, opt, epoch, split
                )
                history[f"list_loss_{split}"].append(losses)
                history[f"list_acc_{split}"].append(acc)
            print()

        torch.save(
            {"model_state_dict": model.state_dict(), **history}, self.cf.path_checkpoint
        )

    # ----- explanations -----

    def explain(self, model, image, mask, label) -> SampleExplanation:
        """Explain one image with GC, SM and IG and score each map by Top-K Overlap.

        Args:
            model: Trained model in eval mode.
            image: (3, H, W) input image.
            mask: (1, H, W) binary ground-truth mask; K is its number of defect pixels.
            label: True class index.
        """
        k = int(mask.sum())
        x = image.unsqueeze(0).to(self.device)

        pred, prob, gradcam, mask_pred = get_gradcam(model, x)
        maps = {
            "GC": gradcam[0],
            "SM": compute_saliency_map(model, x)[0],
            "IG": compute_integrated_gradients(model, x)[0],
        }

        gt = (mask.squeeze(0).cpu().numpy() > 0).astype(np.uint8)
        topk_maps, hits, tko = {}, {}, {}
        for method, expl in maps.items():
            topk_maps[method], topk = topk_mask(expl, k)
            hits[method] = gt & topk
            tko[method] = iou_binary(gt, topk)

        img = image.permute(1, 2, 0).cpu().numpy()
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)

        return SampleExplanation(
            image=img,
            mask_true=gt,
            mask_pred=mask_pred[0, 0],
            label=int(label),
            pred=int(pred[0]),
            prob=float(prob[0]),
            k=k,
            maps=maps,
            topk_maps=topk_maps,
            hits=hits,
            tko=tko,
        )

    def compute_win_rates(self, model, dataset: MultiTaskDataset) -> dict:
        """Compute each method's win-rate per defect class and overall.

        Images without defect pixels (K = 0) and misclassified images are skipped.

        Returns:
            ``{class_idx: win_rates, ..., "overall": win_rates}`` where
            ``win_rates`` is a (3,) array in ``METHODS`` order.
        """
        ranks = {
            i: [] for i, name in dataset.idx_to_class.items() if name != GOOD_CLASS
        }

        for index in range(len(dataset)):
            image, mask, label = dataset[index]
            if mask.sum() == 0:
                continue  # TKO is undefined without defect pixels

            expl = self.explain(model, image, mask, label)
            if expl.pred != expl.label:
                continue  # only rank explanations of correct predictions
            ranks[expl.label].append(expl.ranks)

        win_rates = {}
        for class_idx, class_ranks in ranks.items():
            win_rates[class_idx] = win_rate(class_ranks)
            print(f"Class: {dataset.idx_to_class[class_idx]}")
            print(f"  win rate [GC,SM,IG]: {win_rates[class_idx]}\n")

        win_rates["overall"] = win_rate([r for rs in ranks.values() for r in rs])
        print("Overall win rate [GC,SM,IG]:", win_rates["overall"])
        return win_rates

    def get_results(self) -> dict:
        """Return win-rates and training curves of this seed.

        Trains the model if its checkpoint is missing. Results are cached in
        ``cf.path_results`` and recomputed whenever a new model was trained.

        Returns:
            Dict with ``dict_win_rate_train`` / ``dict_win_rate_test`` (see
            :meth:`compute_win_rates`) and ``dict_metrics_train`` /
            ``dict_metrics_test`` (per-epoch losses and balanced accuracy).
        """
        trained = self.ensure_trained_model()
        if not trained and os.path.exists(self.cf.path_results):
            with open(self.cf.path_results, "rb") as f:
                return pickle.load(f)

        checkpoint = self._load_checkpoint()
        model = self.load_model(checkpoint)
        dataset_train, dataset_test = self.load_datasets()
        results = {
            "dict_win_rate_train": self.compute_win_rates(model, dataset_train),
            "dict_win_rate_test": self.compute_win_rates(model, dataset_test),
            "dict_metrics_train": {
                "loss_train": checkpoint["list_loss_train"],
                "acc_train": checkpoint["list_acc_train"],
            },
            "dict_metrics_test": {
                "loss_test": checkpoint["list_loss_test"],
                "acc_test": checkpoint["list_acc_test"],
            },
        }
        with open(self.cf.path_results, "wb") as f:
            pickle.dump(results, f)
        return results

    # ----- visualisation -----

    def plot_tko_single_image(
        self, model, dataset: MultiTaskDataset, index_sample: int
    ) -> go.Figure:
        """Plot the explanations and TKO scores of one image and save them as SVG, PNG and HTML.

        Rows: input / ground truth / reconstruction, explanation maps,
        Top-K maps, and ground truth AND Top-K.

        Args:
            model: Trained model in eval mode.
            dataset: Dataset to take the image from.
            index_sample: Image index (clipped to the dataset size).
        """
        index_sample = min(index_sample, len(dataset) - 1)
        expl = self.explain(model, *dataset[index_sample])

        titles = (
            "Original Image",
            "Ground Truth",
            "Reconstructed Image",
            *(METHOD_NAMES[m] for m in METHODS),
            *(f"Top K {m}" for m in METHODS),
            *(f"Top K Overlap {m} = {expl.tko[m]:.3f}" for m in METHODS),
        )
        rows, cols = 4, 3
        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=titles,
            horizontal_spacing=0.015,
            vertical_spacing=0.03,
        )

        def add_heatmap(z, row, col, colorscale="Jet"):
            fig.add_trace(
                go.Heatmap(
                    z=z, colorscale=colorscale, showscale=False, zmin=0.0, zmax=1.0
                ),
                row=row,
                col=col,
            )

        fig.add_trace(go.Image(z=(expl.image * 255).astype(np.uint8)), row=1, col=1)
        add_heatmap(expl.mask_true, 1, 2, colorscale="Gray")
        add_heatmap(expl.mask_pred, 1, 3)
        for col, method in enumerate(METHODS, start=1):
            add_heatmap(expl.maps[method], 2, col)
            add_heatmap(expl.topk_maps[method], 3, col)
            add_heatmap(expl.hits[method], 4, col, colorscale="Gray")

        # stable sort keeps the METHODS order on ties, matching rank_methods
        ranking = sorted(METHODS, key=lambda m: -expl.tko[m])
        winner = ranking[0]
        idx_to_class = dataset.idx_to_class
        fig.update_layout(
            height=1600,
            width=1800,
            font=dict(size=14),
            title_text=(
                f"Sample {index_sample} Analysis | "
                f"Pred: {idx_to_class[expl.pred]} ({expl.prob:.2%}) | "
                f"True: {idx_to_class[expl.label]} | "
                f"K: {expl.k} | "
                f"Winner: {winner} (TKO={expl.tko[winner]:.3f}) | "
                f"Ranking: {' > '.join(ranking)} | "
                f"Ranking Score [GC,SM,IG]: {expl.ranks}"
            ),
        )

        # square subplots without ticks, image y-axis pointing down
        for r in range(1, rows + 1):
            for c in range(1, cols + 1):
                i = (r - 1) * cols + c
                axis_style = dict(
                    showticklabels=False,
                    showgrid=False,
                    zeroline=False,
                    constrain="domain",
                )
                fig.update_xaxes(row=r, col=c, **axis_style)
                fig.update_yaxes(
                    row=r,
                    col=c,
                    autorange="reversed",
                    scaleanchor="x" if i == 1 else f"x{i}",
                    scaleratio=1,
                    **axis_style,
                )

        fig.write_image(self.cf.figure_path("tko", "svg"))
        fig.write_image(self.cf.figure_path("tko", "png"))
        fig.write_html(self.cf.figure_path("tko", "html"))
        return fig

    def build_tko_dashboard(self) -> pn.Column:
        """Build a Panel app to browse per-image explanations and TKO scores.

        Widgets select the split, the class and an image of that class.
        """
        self.ensure_trained_model()
        model = self.load_model()
        datasets = dict(zip(("train", "test"), self.load_datasets()))
        classes = datasets["train"].classes

        split_select = pn.widgets.Select(
            name="Kind Data", options=list(datasets), value="test"
        )
        class_select = pn.widgets.Select(
            name="Class", options=classes, value=classes[0]
        )
        index_select = pn.widgets.Select(name="Index Sample", options=[0], value=0)

        @pn.depends(split_select.param.value, class_select.param.value, watch=True)
        def update_index_options(split, class_name):
            # offer only the indices of images from the selected class
            dataset = datasets[split]
            target = dataset.class_to_idx[class_name]
            indices = [i for i, t in enumerate(dataset.targets) if t == target] or [0]
            index_select.options = indices
            index_select.value = indices[0]

        @pn.depends(split_select.param.value, index_select.param.value)
        def view(split, index):
            return pn.pane.Plotly(
                self.plot_tko_single_image(model, datasets[split], index)
            )

        update_index_options(split_select.value, class_select.value)
        return pn.Column(pn.Row(split_select, class_select, index_select), view)
