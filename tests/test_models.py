"""Tests for EfficientNet-B1/B4 model definitions and weight loading."""

import torch
import pytest

from grada_emotion.models import (
    Modified_EfficientNet_B1,
    Modified_EfficientNet_B4,
    load_model,
)


class TestEfficientNetB1:
    """Tests for Modified_EfficientNet_B1."""

    def test_b1_forward_pass_classification_and_regression(self) -> None:
        """B1 with both heads returns a tuple of (classification, regression) tensors."""
        model = Modified_EfficientNet_B1(
            pretrained=False,
            embeddings_layer_neurons=256,
            num_classes=8,
            num_regression_neurons=2,
        )
        model.eval()
        x = torch.randn(2, 3, 240, 240)
        with torch.no_grad():
            out = model(x)
        assert isinstance(out, tuple)
        assert len(out) == 2
        assert out[0].shape == (2, 8)
        assert out[1].shape == (2, 2)

    def test_b1_embeddings_only(self) -> None:
        """B1 with no heads returns raw embeddings."""
        model = Modified_EfficientNet_B1(
            pretrained=False,
            embeddings_layer_neurons=256,
            num_classes=None,
            num_regression_neurons=None,
        )
        model.eval()
        x = torch.randn(1, 3, 240, 240)
        with torch.no_grad():
            out = model(x)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (1, 256)


class TestEfficientNetB4:
    """Tests for Modified_EfficientNet_B4."""

    def test_b4_forward_pass_classification_and_regression(self) -> None:
        """B4 with both heads returns a tuple of (classification, regression) tensors."""
        model = Modified_EfficientNet_B4(
            pretrained=False,
            embeddings_layer_neurons=256,
            num_classes=8,
            num_regression_neurons=2,
        )
        model.eval()
        x = torch.randn(2, 3, 380, 380)
        with torch.no_grad():
            out = model(x)
        assert isinstance(out, tuple)
        assert len(out) == 2
        assert out[0].shape == (2, 8)
        assert out[1].shape == (2, 2)

    def test_b4_embeddings_only(self) -> None:
        """B4 with no heads returns raw embeddings."""
        model = Modified_EfficientNet_B4(
            pretrained=False,
            embeddings_layer_neurons=256,
            num_classes=None,
            num_regression_neurons=None,
        )
        model.eval()
        x = torch.randn(1, 3, 380, 380)
        with torch.no_grad():
            out = model(x)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (1, 256)


class TestLoadModel:
    """Tests for the load_model() factory function."""

    def test_load_b1_weights(self) -> None:
        """load_model('b1') loads weights and produces correct output shapes."""
        model = load_model("b1")
        assert not model.training  # eval mode
        x = torch.randn(1, 3, 240, 240)
        with torch.no_grad():
            out = model(x)
        assert isinstance(out, tuple)
        assert len(out) == 2
        assert out[0].shape == (1, 8)
        assert out[1].shape == (1, 2)

    def test_load_b4_weights(self) -> None:
        """load_model('b4') loads weights and produces correct output shapes."""
        model = load_model("b4")
        assert not model.training  # eval mode
        x = torch.randn(1, 3, 380, 380)
        with torch.no_grad():
            out = model(x)
        assert isinstance(out, tuple)
        assert len(out) == 2
        assert out[0].shape == (1, 8)
        assert out[1].shape == (1, 2)
