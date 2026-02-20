"""EfficientNet-B1/B4 model definitions for facial emotion recognition.

Ported from https://github.com/DresvyanskiyDenis/datatools/blob/master/pytorch_utils/models/CNN_models.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torchvision.models import (
    EfficientNet_B1_Weights,
    EfficientNet_B4_Weights,
    efficientnet_b1,
    efficientnet_b4,
)

WEIGHTS_DIR: Path = Path(__file__).parent.parent / "weights"

_WEIGHT_FILES: dict[str, str] = {
    "b1": "affective_static_efficientNet_b1.pth",
    "b4": "affective_static_efficientNet_b4.pth",
}


class Modified_EfficientNet_B1(nn.Module):
    """EfficientNet-B1 with custom embedding + optional classification/regression heads.

    Architecture:
        1. Base ``efficientnet_b1`` backbone (classifier replaced with ``nn.Identity()``)
        2. Dropout(0.1) -> Linear(1280, *embeddings_layer_neurons*) -> BatchNorm1d -> Tanh
        3. Optional classification head: Linear(*embeddings_layer_neurons*, *num_classes*)
        4. Optional regression head:  Linear(*embeddings_layer_neurons*, *num_regression_neurons*)

    Args:
        pretrained: Use ``EfficientNet_B1_Weights.IMAGENET1K_V2`` weights for the backbone.
        embeddings_layer_neurons: Dimensionality of the embedding layer.
        num_classes: Number of classification outputs. ``None`` disables the head.
        num_regression_neurons: Number of regression outputs. ``None`` disables the head.
    """

    def __init__(
        self,
        pretrained: bool = True,
        embeddings_layer_neurons: int = 256,
        num_classes: Optional[int] = None,
        num_regression_neurons: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.pretrained = pretrained
        self.embeddings_layer_neurons = embeddings_layer_neurons
        self.num_classes = num_classes
        self.num_regression_neurons = num_regression_neurons

        weights = EfficientNet_B1_Weights.IMAGENET1K_V2 if pretrained else None
        self.model = efficientnet_b1(weights=weights)
        self.model.classifier = nn.Identity()

        self.dropout_after_pretrained = nn.Dropout(0.1)
        self.embeddings_layer = nn.Linear(1280, embeddings_layer_neurons)
        self.batchnorm = nn.BatchNorm1d(embeddings_layer_neurons, momentum=0.1, affine=True)
        self.activation_embeddings = nn.Tanh()

        if num_classes:
            self.classifier = nn.Linear(embeddings_layer_neurons, num_classes)
        if num_regression_neurons:
            self.regression = nn.Linear(embeddings_layer_neurons, num_regression_neurons)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Forward pass.

        Returns:
            - Tuple of (classification, regression) tensors when both heads are set.
            - Single tensor when only one head is set.
            - Embedding tensor when no heads are set.
        """
        x = self.model(x)
        x = self.dropout_after_pretrained(x)
        x = self.embeddings_layer(x)
        x = self.batchnorm(x)
        x = self.activation_embeddings(x)

        output: tuple[torch.Tensor, ...] = ()
        if self.num_classes:
            output += (self.classifier(x),)
        if self.num_regression_neurons:
            output += (self.regression(x),)

        if len(output) == 0:
            return x
        if len(output) == 1:
            return output[0]
        return output


class Modified_EfficientNet_B4(nn.Module):
    """EfficientNet-B4 with custom embedding + optional classification/regression heads.

    Architecture:
        1. Base ``efficientnet_b4`` backbone (classifier replaced with ``nn.Identity()``)
        2. Dropout(0.1) -> Linear(1792, *embeddings_layer_neurons*) -> BatchNorm1d -> Tanh
        3. Optional classification head: Linear(*embeddings_layer_neurons*, *num_classes*)
        4. Optional regression head:  Linear(*embeddings_layer_neurons*, *num_regression_neurons*)

    Args:
        pretrained: Use ``EfficientNet_B4_Weights.IMAGENET1K_V1`` weights for the backbone.
        embeddings_layer_neurons: Dimensionality of the embedding layer.
        num_classes: Number of classification outputs. ``None`` disables the head.
        num_regression_neurons: Number of regression outputs. ``None`` disables the head.
    """

    def __init__(
        self,
        pretrained: bool = True,
        embeddings_layer_neurons: int = 256,
        num_classes: Optional[int] = None,
        num_regression_neurons: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.pretrained = pretrained
        self.embeddings_layer_neurons = embeddings_layer_neurons
        self.num_classes = num_classes
        self.num_regression_neurons = num_regression_neurons

        weights = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = efficientnet_b4(weights=weights)
        self.model.classifier = nn.Identity()

        self.dropout_after_pretrained = nn.Dropout(0.1)
        self.embeddings_layer = nn.Linear(1792, embeddings_layer_neurons)
        self.batchnorm = nn.BatchNorm1d(embeddings_layer_neurons, momentum=0.1, affine=True)
        self.activation_embeddings = nn.Tanh()

        if num_classes:
            self.classifier = nn.Linear(embeddings_layer_neurons, num_classes)
        if num_regression_neurons:
            self.regression = nn.Linear(embeddings_layer_neurons, num_regression_neurons)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Forward pass.

        Returns:
            - Tuple of (classification, regression) tensors when both heads are set.
            - Single tensor when only one head is set.
            - Embedding tensor when no heads are set.
        """
        x = self.model(x)
        x = self.dropout_after_pretrained(x)
        x = self.embeddings_layer(x)
        x = self.batchnorm(x)
        x = self.activation_embeddings(x)

        output: tuple[torch.Tensor, ...] = ()
        if self.num_classes:
            output += (self.classifier(x),)
        if self.num_regression_neurons:
            output += (self.regression(x),)

        if len(output) == 0:
            return x
        if len(output) == 1:
            return output[0]
        return output


def load_model(
    variant: str,
    device: torch.device | str = "cpu",
    weights_path: Optional[str | Path] = None,
) -> Modified_EfficientNet_B1 | Modified_EfficientNet_B4:
    """Factory function to create a model and load pretrained weights.

    Args:
        variant: ``"b1"`` or ``"b4"``.
        device: Target device for the model and weights.
        weights_path: Optional custom path to ``.pth`` weights file.
            If ``None``, uses the default path under ``weights/``.

    Returns:
        Model in eval mode with loaded weights.

    Raises:
        ValueError: If *variant* is not ``"b1"`` or ``"b4"``.
        FileNotFoundError: If the weight file does not exist.
    """
    variant = variant.lower()
    if variant not in _WEIGHT_FILES:
        msg = f"Unknown variant {variant!r}. Choose 'b1' or 'b4'."
        raise ValueError(msg)

    weight_path = Path(weights_path) if weights_path else WEIGHTS_DIR / _WEIGHT_FILES[variant]
    if not weight_path.exists():
        msg = f"Weight file not found: {weight_path}"
        raise FileNotFoundError(msg)

    model_cls = Modified_EfficientNet_B1 if variant == "b1" else Modified_EfficientNet_B4
    model = model_cls(
        pretrained=False,
        embeddings_layer_neurons=256,
        num_classes=8,
        num_regression_neurons=2,
    )

    state_dict = torch.load(weight_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    return model
