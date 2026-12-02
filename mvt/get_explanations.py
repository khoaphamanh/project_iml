"""Gradient-based explanations: Grad-CAM, Saliency Map and Integrated Gradients.

Each method explains the predicted class unless a target class is given, and
returns one (H, W) map per image, min-max normalised to [0, 1].
"""

import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients

from .custom_model_mvt import EfficientNetB0Autoencoder


def normalize_per_sample(t: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Min-max normalise each sample of a batch to [0, 1] independently."""
    flat = t.flatten(1)
    shape = (-1,) + (1,) * (t.dim() - 1)
    lo = flat.min(dim=1).values.view(shape)
    hi = flat.max(dim=1).values.view(shape)
    return (t - lo) / (hi - lo + eps)


def _resolve_target(logits: torch.Tensor, target_class) -> torch.Tensor:
    """Return one target index per sample: the prediction if ``target_class`` is None.

    ``target_class`` may also be an int (same class for the whole batch) or a
    sequence/tensor with one class per sample.
    """
    if target_class is None:
        return logits.argmax(dim=1)
    target = torch.as_tensor(target_class, device=logits.device)
    return target.expand(logits.shape[0]) if target.dim() == 0 else target


def get_gradcam(
    model: EfficientNetB0Autoencoder, input_tensor: torch.Tensor, target_class=None
):
    """Compute Grad-CAM on the last encoder feature map.

    The same forward pass also yields the prediction and the reconstructed mask,
    which are returned too.

    Args:
        model: Trained multitask model.
        input_tensor: (B, 3, H, W) input batch.
        target_class: Class to explain; ``None`` explains the predicted class.

    Returns:
        y_pred: (B,) predicted class indices.
        y_prob: (B,) softmax probability of the predicted class.
        gradcam: (B, H, W) Grad-CAM upsampled to the input size, in [0, 1].
        mask_pred: (B, 1, H, W) sigmoid of the mask logits, min-max normalised.
    """
    model.eval()
    logits, mask_logits, features = model.forward_with_features(input_tensor)
    features.retain_grad()
    target = _resolve_target(logits, target_class)

    # backprop the summed target scores; each sample only gets its own gradient
    model.zero_grad()
    logits.gather(1, target[:, None]).sum().backward()

    # alpha_k = spatial mean of dScore/dA^k;  CAM = ReLU(sum_k alpha_k * A^k)
    alpha = features.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((alpha * features).sum(dim=1, keepdim=True))
    cam = F.interpolate(
        cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False
    )
    gradcam = normalize_per_sample(cam.squeeze(1))

    mask_pred = normalize_per_sample(torch.sigmoid(mask_logits))
    y_prob = torch.softmax(logits, dim=1).amax(dim=1)
    return (
        logits.argmax(dim=1).cpu().numpy(),
        y_prob.detach().cpu().numpy(),
        gradcam.detach().cpu().numpy(),
        mask_pred.detach().cpu().numpy(),
    )


def compute_saliency_map(
    model: EfficientNetB0Autoencoder, input_tensor: torch.Tensor, target_class=None
):
    """Compute the saliency map: max over colour channels of |dScore/dInput|.

    Args:
        model: Trained multitask model.
        input_tensor: (B, 3, H, W) input batch (left unchanged).
        target_class: Class to explain; ``None`` explains the predicted class.

    Returns:
        (B, H, W) saliency maps in [0, 1].
    """
    model.eval()
    x = input_tensor.detach().clone().requires_grad_(True)
    logits, _ = model(x)
    target = _resolve_target(logits, target_class)

    model.zero_grad()
    logits.gather(1, target[:, None]).sum().backward()

    saliency = x.grad.abs().amax(dim=1)
    return normalize_per_sample(saliency).cpu().numpy()


def compute_integrated_gradients(
    model: EfficientNetB0Autoencoder,
    input_tensor: torch.Tensor,
    target_class=None,
    n_steps: int = 25,
):
    """Compute Integrated Gradients from an all-black baseline.

    Attributions are made absolute and summed over the colour channels.

    Args:
        model: Trained multitask model.
        input_tensor: (B, 3, H, W) input batch.
        target_class: Class to explain; ``None`` explains the predicted class.
        n_steps: Number of steps of the path integral.

    Returns:
        (B, H, W) attribution maps in [0, 1].
    """
    model.eval()
    with torch.no_grad():
        logits, _ = model(input_tensor)
    target = _resolve_target(logits, target_class)

    # captum needs a forward function that returns only the class logits
    ig = IntegratedGradients(lambda x: model(x)[0])
    attributions = ig.attribute(
        input_tensor,
        baselines=torch.zeros_like(input_tensor),
        target=target,
        n_steps=n_steps,
        internal_batch_size=1,
    )
    ig_map = attributions.abs().sum(dim=1)
    return normalize_per_sample(ig_map).detach().cpu().numpy()
