"""EfficientNet-B0 multitask model: defect classifier plus defect-mask decoder."""

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

ENCODER_CHANNELS = 1280  # channels of the last EfficientNet-B0 feature map


class EfficientNetB0Autoencoder(nn.Module):
    """EfficientNet-B0 encoder with a classification head and a mask decoder.

    The encoder maps a (B, 3, 224, 224) image to (B, 1280, 7, 7) features.
    The classifier average-pools them into class logits. The decoder upsamples
    them with five stride-2 transposed convolutions to (B, 1, 224, 224) mask logits.

    Args:
        num_classes: Number of output classes.
        decoder_base_channels: Width of the first decoder stage.
        n_trainable_blocks: Number of trailing encoder stages to fine-tune; the
            others are frozen.
        pretrained: Initialise the encoder with ImageNet weights. Use ``False``
            when the weights are loaded from a checkpoint anyway.
    """

    def __init__(
        self,
        num_classes: int = 5,
        decoder_base_channels: int = 16,
        n_trainable_blocks: int = 9,
        pretrained: bool = True,
    ):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.encoder = efficientnet_b0(weights=weights).features
        self.set_trainable_blocks(n_trainable_blocks)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.decoder = self._build_decoder(decoder_base_channels)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(ENCODER_CHANNELS, num_classes),
        )

    @staticmethod
    def _build_decoder(base: int) -> nn.Sequential:
        """Build the decoder: five 2x upsampling stages (7 -> 224 px) and a 1-channel output conv."""
        widths = [
            base,
            max(base // 2, 32),
            max(base // 4, 16),
            max(base // 8, 8),
            max(base // 16, 4),
        ]
        layers, in_ch = [], ENCODER_CHANNELS
        for out_ch in widths:
            layers += [
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
            ]
            in_ch = out_ch
        layers.append(nn.Conv2d(in_ch, 1, kernel_size=3, padding=1))
        return nn.Sequential(*layers)

    def set_trainable_blocks(self, n: int) -> None:
        """Freeze the encoder except for its last ``n`` stages (``n <= 0`` freezes all)."""
        blocks = list(self.encoder.children())
        n_frozen = len(blocks) - max(0, min(n, len(blocks)))
        for i, block in enumerate(blocks):
            for param in block.parameters():
                param.requires_grad = i >= n_frozen

    def forward_with_features(self, x: torch.Tensor):
        """Run the model and also return the encoder feature map.

        Returns:
            logits: (B, num_classes) class logits.
            mask_logits: (B, 1, H, W) defect-mask logits.
            features: (B, 1280, H/32, W/32) last encoder feature map (used by Grad-CAM).
        """
        features = self.encoder(x)
        mask_logits = self.decoder(features)
        logits = self.classifier(torch.flatten(self.avgpool(features), 1))
        return logits, mask_logits, features

    def forward(self, x: torch.Tensor):
        """Return ``(logits, mask_logits)``; see :meth:`forward_with_features`."""
        logits, mask_logits, _ = self.forward_with_features(x)
        return logits, mask_logits
