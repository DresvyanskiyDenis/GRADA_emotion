"""Image preprocessing for emotion recognition models.

Replicates the exact preprocessing used during training:
1. Aspect-ratio-preserving resize with black padding to square
2. ImageNet normalization (mean/std)

WARNING: Altering this pipeline will produce incorrect predictions.
"""

from typing import Union

import numpy as np
import torch
from PIL import Image
from PIL.Image import Resampling
from torchvision.transforms import functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MODEL_INPUT_SIZES = {
    "b1": 240,
    "b4": 380,
}


def resize_image_saving_aspect_ratio(
    image: Union[torch.Tensor, np.ndarray], expected_size: int
) -> Union[torch.Tensor, np.ndarray]:
    """Resize image preserving aspect ratio, pad shorter side with black to make square."""
    if isinstance(image, torch.Tensor):
        im = image.permute(1, 2, 0).cpu().detach().numpy()
        im = Image.fromarray(im)
    else:
        im = Image.fromarray(image)

    old_size = im.size  # (width, height)
    ratio = float(expected_size) / max(old_size)
    new_size = tuple([int(x * ratio) for x in old_size])

    im = im.resize(new_size, Resampling.BILINEAR)

    new_im = Image.new("RGB", (expected_size, expected_size))
    new_im.paste(im, ((expected_size - new_size[0]) // 2, (expected_size - new_size[1]) // 2))

    if isinstance(image, torch.Tensor):
        return F.pil_to_tensor(new_im)
    else:
        return np.array(new_im)


def normalize_image(image: torch.Tensor) -> torch.Tensor:
    """Convert to float and apply ImageNet normalization."""
    if not isinstance(image, torch.Tensor):
        image = F.pil_to_tensor(image)
    image = F.convert_image_dtype(image, torch.float)
    image = F.normalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return image


def preprocess_face(image: Union[torch.Tensor, np.ndarray], model_variant: str) -> torch.Tensor:
    """Full preprocessing pipeline: resize + normalize."""
    expected_size = MODEL_INPUT_SIZES[model_variant]
    resized = resize_image_saving_aspect_ratio(image, expected_size)
    if isinstance(resized, np.ndarray):
        resized = F.pil_to_tensor(Image.fromarray(resized))
    return normalize_image(resized)
