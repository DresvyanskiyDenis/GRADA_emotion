# GRADA Emotion Recognition — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a self-contained Python library that loads pre-trained EfficientNet-B1/B4 models for facial emotion recognition (8-class expression + valence-arousal regression), with face detection via RetinaFace and exact training-time preprocessing.

**Architecture:** PyTorch models ported from the `datatools` repo, wrapped in a high-level `EmotionPredictor` API. Preprocessing replicates aspect-ratio-preserving resize + ImageNet normalization. RetinaFace handles face detection for end-to-end inference.

**Tech Stack:** Python 3.12+, PyTorch, torchvision, retina-face, Pillow, Poetry, ruff, pytest

---

### Task 1: Project scaffolding and Git setup

**Files:**
- Modify: `pyproject.toml`
- Create: `grada_emotion/__init__.py`
- Create: `tests/__init__.py`
- Create: `Makefile`
- Create: `.pre-commit-config.yaml`
- Create: `.gitattributes`
- Create: `.gitignore`

**Step 1: Initialize git repo and set up LFS**

```bash
cd /home/agent/MyProjects/GRADA_emotion
git init
git lfs install
git checkout -b feature/initial-setup
```

**Step 2: Create `.gitattributes` for LFS tracking**

```
*.pth filter=lfs diff=lfs merge=lfs -text
```

**Step 3: Create `.gitignore`**

```
__pycache__/
*.pyc
.venv/
dist/
*.egg-info/
.ruff_cache/
.pytest_cache/
```

**Step 4: Update `pyproject.toml`**

Add remaining dependencies and dev tools. The file already has torch, torchvision, numpy.
Add: `retina-face`, `Pillow`, `pandas`.
Dev deps: `ruff`, `pytest`.

```toml
[project]
name = "grada-emotion"
version = "0.1.0"
description = "Facial emotion recognition with EfficientNet-B1/B4 models"
authors = [
    {name = "Denis Dresvyanskiy"}
]
license = {text = "Apache-2.0"}
requires-python = ">=3.12,<3.15"
dependencies = [
    "torch (>=2.10.0,<3.0.0)",
    "torchvision (>=0.25.0,<0.26.0)",
    "numpy (>=2.4.2,<3.0.0)",
    "retina-face (>=0.0.17)",
    "Pillow (>=10.0.0)",
    "pandas (>=2.0.0)",
]

[tool.poetry.group.dev.dependencies]
ruff = ">=0.9.0"
pytest = ">=8.0.0"

[build-system]
requires = ["poetry-core>=2.0.0,<3.0.0"]
build-backend = "poetry.core.masonry.api"

[tool.ruff]
line-length = 120
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I", "UP"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

**Step 5: Create package stubs**

`grada_emotion/__init__.py`:
```python
"""GRADA Emotion Recognition — facial emotion recognition with EfficientNet models."""

__version__ = "0.1.0"
```

`tests/__init__.py`: empty file.

**Step 6: Create `Makefile`**

```makefile
.PHONY: install

install:
	poetry install
```

**Step 7: Create `.pre-commit-config.yaml`**

```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.9.10
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
```

**Step 8: Install dependencies**

```bash
poetry install
```

**Step 9: Copy weight files into repo**

```bash
mkdir -p weights
cp /home/agent/affective_static_efficientNet_b1.pth weights/
cp /home/agent/affective_static_efficientNet_b4.pth weights/
```

**Step 10: Commit**

```bash
git add .gitattributes .gitignore pyproject.toml Makefile .pre-commit-config.yaml \
  grada_emotion/__init__.py tests/__init__.py weights/ docs/
git commit -m "feat: initial project scaffolding with Poetry, LFS, and weights"
```

---

### Task 2: Model definitions

**Files:**
- Create: `grada_emotion/models.py`
- Create: `tests/test_models.py`

**Step 1: Write the failing test**

`tests/test_models.py`:
```python
import torch

from grada_emotion.models import Modified_EfficientNet_B1, Modified_EfficientNet_B4


def test_b1_forward_pass_classification_and_regression():
    model = Modified_EfficientNet_B1(
        pretrained=False, embeddings_layer_neurons=256, num_classes=8, num_regression_neurons=2
    )
    model.eval()
    x = torch.randn(2, 3, 240, 240)
    output = model(x)
    assert isinstance(output, tuple)
    assert output[0].shape == (2, 8)
    assert output[1].shape == (2, 2)


def test_b4_forward_pass_classification_and_regression():
    model = Modified_EfficientNet_B4(
        pretrained=False, embeddings_layer_neurons=256, num_classes=8, num_regression_neurons=2
    )
    model.eval()
    x = torch.randn(2, 3, 380, 380)
    output = model(x)
    assert isinstance(output, tuple)
    assert output[0].shape == (2, 8)
    assert output[1].shape == (2, 2)


def test_b1_embeddings_only():
    model = Modified_EfficientNet_B1(pretrained=False, embeddings_layer_neurons=256)
    model.eval()
    x = torch.randn(1, 3, 240, 240)
    output = model(x)
    assert output.shape == (1, 256)


def test_b4_embeddings_only():
    model = Modified_EfficientNet_B4(pretrained=False, embeddings_layer_neurons=256)
    model.eval()
    x = torch.randn(1, 3, 380, 380)
    output = model(x)
    assert output.shape == (1, 256)
```

**Step 2: Run test to verify it fails**

```bash
poetry run pytest tests/test_models.py -v
```
Expected: FAIL — `ImportError: cannot import name 'Modified_EfficientNet_B1'`

**Step 3: Write implementation**

`grada_emotion/models.py` — port from `datatools/pytorch_utils/models/CNN_models.py`:

```python
"""EfficientNet-based emotion recognition models.

Ported from https://github.com/DresvyanskiyDenis/datatools/blob/master/pytorch_utils/models/CNN_models.py
Architecture: base EfficientNet with classifier head replaced by custom
embedding + classification + regression heads.
"""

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

WEIGHTS_DIR = Path(__file__).parent.parent / "weights"


class Modified_EfficientNet_B1(nn.Module):

    def __init__(
        self,
        pretrained: bool = True,
        embeddings_layer_neurons: int = 256,
        num_classes: Optional[int] = None,
        num_regression_neurons: Optional[int] = None,
    ):
        super().__init__()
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
        x = self.model(x)
        x = self.dropout_after_pretrained(x)
        x = self.embeddings_layer(x)
        x = self.batchnorm(x)
        x = self.activation_embeddings(x)
        output = ()

        if self.num_classes:
            output += (self.classifier(x),)
        if self.num_regression_neurons:
            output += (self.regression(x),)

        if len(output) == 0:
            return x
        elif len(output) == 1:
            return output[0]
        else:
            return output


class Modified_EfficientNet_B4(nn.Module):

    def __init__(
        self,
        pretrained: bool = True,
        embeddings_layer_neurons: int = 256,
        num_classes: Optional[int] = None,
        num_regression_neurons: Optional[int] = None,
    ):
        super().__init__()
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
        x = self.model(x)
        x = self.dropout_after_pretrained(x)
        x = self.embeddings_layer(x)
        x = self.batchnorm(x)
        x = self.activation_embeddings(x)
        output = ()

        if self.num_classes:
            output += (self.classifier(x),)
        if self.num_regression_neurons:
            output += (self.regression(x),)

        if len(output) == 0:
            return x
        elif len(output) == 1:
            return output[0]
        else:
            return output


def load_model(
    variant: str = "b4",
    device: str = "cpu",
    weights_path: Optional[str | Path] = None,
) -> Modified_EfficientNet_B1 | Modified_EfficientNet_B4:
    """Create model and load pre-trained emotion recognition weights.

    Args:
        variant: "b1" or "b4".
        device: Device string ("cpu", "cuda", "cuda:0", etc.).
        weights_path: Path to .pth file. If None, uses bundled weights.

    Returns:
        Model with loaded weights, in eval mode, on the specified device.
    """
    if variant == "b1":
        model = Modified_EfficientNet_B1(
            pretrained=False, embeddings_layer_neurons=256, num_classes=8, num_regression_neurons=2
        )
        default_weights = WEIGHTS_DIR / "affective_static_efficientNet_b1.pth"
    elif variant == "b4":
        model = Modified_EfficientNet_B4(
            pretrained=False, embeddings_layer_neurons=256, num_classes=8, num_regression_neurons=2
        )
        default_weights = WEIGHTS_DIR / "affective_static_efficientNet_b4.pth"
    else:
        raise ValueError(f"Unknown variant: {variant}. Use 'b1' or 'b4'.")

    path = Path(weights_path) if weights_path else default_weights
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
```

**Step 4: Run test to verify it passes**

```bash
poetry run pytest tests/test_models.py -v
```
Expected: all 4 tests PASS.

**Step 5: Add weight loading test**

Add to `tests/test_models.py`:
```python
from grada_emotion.models import load_model

def test_load_b1_weights():
    model = load_model("b1", device="cpu")
    x = torch.randn(1, 3, 240, 240)
    cls_out, reg_out = model(x)
    assert cls_out.shape == (1, 8)
    assert reg_out.shape == (1, 2)

def test_load_b4_weights():
    model = load_model("b4", device="cpu")
    x = torch.randn(1, 3, 380, 380)
    cls_out, reg_out = model(x)
    assert cls_out.shape == (1, 8)
    assert reg_out.shape == (1, 2)
```

**Step 6: Run all model tests**

```bash
poetry run pytest tests/test_models.py -v
```
Expected: all 6 tests PASS.

**Step 7: Commit**

```bash
git add grada_emotion/models.py tests/test_models.py
git commit -m "feat: add EfficientNet-B1/B4 model definitions with weight loading"
```

---

### Task 3: Preprocessing pipeline

**Files:**
- Create: `grada_emotion/preprocessing.py`
- Create: `tests/test_preprocessing.py`

**Step 1: Write the failing test**

`tests/test_preprocessing.py`:
```python
import numpy as np
import torch

from grada_emotion.preprocessing import preprocess_face, resize_image_saving_aspect_ratio


def test_resize_square_image():
    """Square image should just resize, no padding needed."""
    img = torch.randint(0, 255, (3, 100, 100), dtype=torch.uint8)
    result = resize_image_saving_aspect_ratio(img, expected_size=240)
    assert result.shape == (3, 240, 240)


def test_resize_landscape_image():
    """Landscape image: width > height. Height gets padded."""
    img = torch.randint(0, 255, (3, 100, 200), dtype=torch.uint8)
    result = resize_image_saving_aspect_ratio(img, expected_size=240)
    assert result.shape == (3, 240, 240)


def test_resize_portrait_image():
    """Portrait image: height > width. Width gets padded."""
    img = torch.randint(0, 255, (3, 200, 100), dtype=torch.uint8)
    result = resize_image_saving_aspect_ratio(img, expected_size=240)
    assert result.shape == (3, 240, 240)


def test_resize_numpy_input():
    """Numpy array input should return numpy array."""
    img = np.random.randint(0, 255, (100, 200, 3), dtype=np.uint8)
    result = resize_image_saving_aspect_ratio(img, expected_size=240)
    assert isinstance(result, np.ndarray)
    assert result.shape == (240, 240, 3)


def test_preprocess_face_b1():
    """Full preprocessing pipeline for B1: resize to 240 + normalize."""
    img = torch.randint(0, 255, (3, 150, 200), dtype=torch.uint8)
    result = preprocess_face(img, model_variant="b1")
    assert result.shape == (3, 240, 240)
    assert result.dtype == torch.float32


def test_preprocess_face_b4():
    """Full preprocessing pipeline for B4: resize to 380 + normalize."""
    img = torch.randint(0, 255, (3, 150, 200), dtype=torch.uint8)
    result = preprocess_face(img, model_variant="b4")
    assert result.shape == (3, 380, 380)
    assert result.dtype == torch.float32
```

**Step 2: Run test to verify it fails**

```bash
poetry run pytest tests/test_preprocessing.py -v
```
Expected: FAIL — `ImportError`

**Step 3: Write implementation**

`grada_emotion/preprocessing.py` — ported from `datatools/pytorch_utils/models/input_preprocessing.py`:

```python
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

# ImageNet normalization — same for both EfficientNet-B1 and B4
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Expected input sizes per model variant
MODEL_INPUT_SIZES = {
    "b1": 240,
    "b4": 380,
}


def resize_image_saving_aspect_ratio(
    image: Union[torch.Tensor, np.ndarray], expected_size: int
) -> Union[torch.Tensor, np.ndarray]:
    """Resize image preserving aspect ratio, pad shorter side with black to make square.

    Args:
        image: Input image. torch.Tensor (C, H, W) uint8 or np.ndarray (H, W, C) uint8.
        expected_size: Target size for the square output.

    Returns:
        Square image of shape (C, expected_size, expected_size) for Tensor
        or (expected_size, expected_size, C) for ndarray.
    """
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
    """Convert to float and apply ImageNet normalization.

    Args:
        image: Tensor (C, H, W), uint8 or float.

    Returns:
        Normalized float32 tensor.
    """
    if not isinstance(image, torch.Tensor):
        image = F.pil_to_tensor(image)
    image = F.convert_image_dtype(image, torch.float)
    image = F.normalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return image


def preprocess_face(image: Union[torch.Tensor, np.ndarray], model_variant: str) -> torch.Tensor:
    """Full preprocessing pipeline: resize + normalize.

    Args:
        image: Face image. torch.Tensor (C, H, W) or np.ndarray (H, W, C).
        model_variant: "b1" or "b4".

    Returns:
        Preprocessed float32 tensor (C, expected_size, expected_size).
    """
    expected_size = MODEL_INPUT_SIZES[model_variant]
    resized = resize_image_saving_aspect_ratio(image, expected_size)
    if isinstance(resized, np.ndarray):
        resized = F.pil_to_tensor(Image.fromarray(resized))
    return normalize_image(resized)
```

**Step 4: Run test to verify it passes**

```bash
poetry run pytest tests/test_preprocessing.py -v
```
Expected: all 6 tests PASS.

**Step 5: Commit**

```bash
git add grada_emotion/preprocessing.py tests/test_preprocessing.py
git commit -m "feat: add preprocessing pipeline with aspect-ratio resize and normalization"
```

---

### Task 4: Face detection wrapper

**Files:**
- Create: `grada_emotion/face_detection.py`
- Create: `tests/test_face_detection.py`

**Step 1: Write the failing test**

`tests/test_face_detection.py`:
```python
import numpy as np

from grada_emotion.face_detection import detect_and_crop_faces


def test_detect_and_crop_returns_list():
    """Should return a list (possibly empty) of cropped face arrays."""
    # Create a dummy image — face detection may not find a face here,
    # but the function should not crash and should return a list.
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    faces = detect_and_crop_faces(img)
    assert isinstance(faces, list)


def test_detect_and_crop_face_shape():
    """Each returned face should be (H, W, 3) numpy array."""
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    faces = detect_and_crop_faces(img)
    for face in faces:
        assert isinstance(face, np.ndarray)
        assert face.ndim == 3
        assert face.shape[2] == 3
```

**Step 2: Run test to verify it fails**

```bash
poetry run pytest tests/test_face_detection.py -v
```
Expected: FAIL — `ImportError`

**Step 3: Write implementation**

`grada_emotion/face_detection.py`:
```python
"""Face detection using RetinaFace.

Detects faces in images and returns cropped face regions ready for preprocessing.
"""

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image
from retinaface import RetinaFace


def detect_and_crop_faces(
    image: Union[str, Path, np.ndarray],
    threshold: float = 0.9,
) -> list[np.ndarray]:
    """Detect faces and return cropped face regions.

    Args:
        image: Input image as numpy array (H, W, 3) BGR/RGB, or path to image file.
        threshold: Detection confidence threshold (default 0.9).

    Returns:
        List of cropped face images as numpy arrays (H, W, 3) in RGB.
    """
    if isinstance(image, (str, Path)):
        img_path = str(image)
        img_array = np.array(Image.open(img_path).convert("RGB"))
        detections = RetinaFace.detect_faces(img_path, threshold=threshold)
    else:
        img_array = image
        detections = RetinaFace.detect_faces(image, threshold=threshold)

    if not isinstance(detections, dict):
        return []

    faces = []
    for face_key in detections:
        face_data = detections[face_key]
        x1, y1, x2, y2 = face_data["facial_area"]
        # Clamp to image boundaries
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(img_array.shape[1], x2)
        y2 = min(img_array.shape[0], y2)
        face_crop = img_array[y1:y2, x1:x2]
        if face_crop.size > 0:
            faces.append(face_crop)

    return faces
```

**Step 4: Run test to verify it passes**

```bash
poetry run pytest tests/test_face_detection.py -v
```
Expected: all tests PASS (detect may return empty list on random noise — that's fine).

**Step 5: Commit**

```bash
git add grada_emotion/face_detection.py tests/test_face_detection.py
git commit -m "feat: add RetinaFace face detection wrapper"
```

---

### Task 5: EmotionPredictor high-level API

**Files:**
- Create: `grada_emotion/predictor.py`
- Create: `tests/test_predictor.py`
- Modify: `grada_emotion/__init__.py`

**Step 1: Write the failing test**

`tests/test_predictor.py`:
```python
import numpy as np
import torch

from grada_emotion.predictor import EmotionPredictor, PredictionResult, EMOTION_LABELS


def test_emotion_labels_order():
    """Verify the class ordering matches EmotionRecognition repo."""
    assert EMOTION_LABELS == [
        "Neutral", "Happiness", "Sadness", "Surprise",
        "Fear", "Disgust", "Anger", "Contempt",
    ]


def test_prediction_result_structure():
    """PredictionResult should have expressions dict, valence, arousal, embedding."""
    result = PredictionResult(
        expressions={"Neutral": 0.8, "Happiness": 0.2},
        valence=0.1,
        arousal=-0.3,
        embedding=np.zeros(256),
    )
    assert isinstance(result.expressions, dict)
    assert isinstance(result.valence, float)
    assert isinstance(result.arousal, float)
    assert result.embedding.shape == (256,)


def test_predictor_predict_from_face_b1():
    """Predict from a pre-cropped face tensor."""
    predictor = EmotionPredictor(model_variant="b1", device="cpu")
    face = np.random.randint(0, 255, (120, 100, 3), dtype=np.uint8)
    result = predictor.predict_from_face(face)
    assert len(result.expressions) == 8
    assert all(label in result.expressions for label in EMOTION_LABELS)
    assert isinstance(result.valence, float)
    assert isinstance(result.arousal, float)
    assert result.embedding.shape == (256,)


def test_predictor_predict_from_face_b4():
    """Predict from a pre-cropped face tensor."""
    predictor = EmotionPredictor(model_variant="b4", device="cpu")
    face = np.random.randint(0, 255, (120, 100, 3), dtype=np.uint8)
    result = predictor.predict_from_face(face)
    assert len(result.expressions) == 8
    assert isinstance(result.valence, float)
    assert isinstance(result.arousal, float)
```

**Step 2: Run test to verify it fails**

```bash
poetry run pytest tests/test_predictor.py -v
```
Expected: FAIL — `ImportError`

**Step 3: Write implementation**

`grada_emotion/predictor.py`:
```python
"""High-level emotion prediction API.

Provides EmotionPredictor class for easy inference from face images or raw images.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image

from grada_emotion.face_detection import detect_and_crop_faces
from grada_emotion.models import load_model
from grada_emotion.preprocessing import preprocess_face

# Class ordering from EmotionRecognition repo — NOT AffWild2 ordering.
# AffWild2 uses: Neutral, Anger, Disgust, Fear, Happiness, Sadness, Surprise, Other
# These models use the ordering below (with Contempt instead of Other).
EMOTION_LABELS: list[str] = [
    "Neutral",    # 0
    "Happiness",  # 1
    "Sadness",    # 2
    "Surprise",   # 3
    "Fear",       # 4
    "Disgust",    # 5
    "Anger",      # 6
    "Contempt",   # 7
]


@dataclass
class PredictionResult:
    """Result of emotion prediction for a single face.

    Attributes:
        expressions: Dict mapping emotion name to softmax probability.
        valence: Predicted valence value (continuous).
        arousal: Predicted arousal value (continuous).
        embedding: 256-dim face embedding vector.
    """

    expressions: dict[str, float]
    valence: float
    arousal: float
    embedding: np.ndarray


class EmotionPredictor:
    """High-level API for facial emotion recognition.

    Args:
        model_variant: "b1" or "b4".
        device: Device string ("cpu", "cuda", etc.).
        weights_path: Optional custom path to .pth weights file.

    Example:
        >>> predictor = EmotionPredictor(model_variant="b4", device="cpu")
        >>> result = predictor.predict_from_face(face_image)
        >>> print(result.expressions)
        {'Neutral': 0.82, 'Happiness': 0.05, ...}
    """

    def __init__(
        self,
        model_variant: str = "b4",
        device: str = "cpu",
        weights_path: Optional[Union[str, Path]] = None,
    ):
        self.model_variant = model_variant
        self.device = device
        self.model = load_model(variant=model_variant, device=device, weights_path=weights_path)

    def predict_from_face(self, face_image: Union[np.ndarray, torch.Tensor]) -> PredictionResult:
        """Predict emotions from a pre-cropped face image.

        Args:
            face_image: Face image as numpy array (H, W, 3) or torch.Tensor (C, H, W).

        Returns:
            PredictionResult with expression probabilities, valence, arousal, embedding.
        """
        preprocessed = preprocess_face(face_image, self.model_variant)
        batch = preprocessed.unsqueeze(0).to(self.device)

        with torch.no_grad():
            # Get embeddings by temporarily accessing internal state
            x = self.model.model(batch)
            x = self.model.dropout_after_pretrained(x)
            x = self.model.embeddings_layer(x)
            x = self.model.batchnorm(x)
            x = self.model.activation_embeddings(x)
            embedding = x.cpu().numpy().squeeze()

            cls_out = self.model.classifier(x)
            reg_out = self.model.regression(x)

        probs = torch.softmax(cls_out, dim=-1).cpu().numpy().squeeze()
        expressions = {label: float(probs[i]) for i, label in enumerate(EMOTION_LABELS)}

        reg_values = reg_out.cpu().numpy().squeeze()
        valence = float(reg_values[0])
        arousal = float(reg_values[1])

        return PredictionResult(
            expressions=expressions,
            valence=valence,
            arousal=arousal,
            embedding=embedding,
        )

    def predict_from_image(
        self,
        image: Union[str, Path, np.ndarray],
        detection_threshold: float = 0.9,
    ) -> list[PredictionResult]:
        """Detect faces in image and predict emotions for each.

        Args:
            image: Raw image as numpy array (H, W, 3), or path to image file.
            detection_threshold: RetinaFace confidence threshold.

        Returns:
            List of PredictionResult, one per detected face.
        """
        if isinstance(image, (str, Path)):
            img_array = np.array(Image.open(image).convert("RGB"))
        else:
            img_array = image

        faces = detect_and_crop_faces(img_array, threshold=detection_threshold)
        return [self.predict_from_face(face) for face in faces]
```

**Step 4: Update `grada_emotion/__init__.py`**

```python
"""GRADA Emotion Recognition — facial emotion recognition with EfficientNet models."""

__version__ = "0.1.0"

from grada_emotion.predictor import EMOTION_LABELS, EmotionPredictor, PredictionResult

__all__ = ["EmotionPredictor", "PredictionResult", "EMOTION_LABELS"]
```

**Step 5: Run test to verify it passes**

```bash
poetry run pytest tests/test_predictor.py -v
```
Expected: all tests PASS.

**Step 6: Commit**

```bash
git add grada_emotion/predictor.py grada_emotion/__init__.py tests/test_predictor.py
git commit -m "feat: add EmotionPredictor high-level API with expression and VA prediction"
```

---

### Task 6: Example script and README

**Files:**
- Create: `examples/inference_example.py`
- Create: `README.md`

**Step 1: Create example script**

`examples/inference_example.py`:
```python
"""Example: run emotion recognition on an image.

Usage:
    poetry run python examples/inference_example.py --image path/to/image.jpg
    poetry run python examples/inference_example.py --image path/to/image.jpg --model b1
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from grada_emotion import EmotionPredictor


def main():
    parser = argparse.ArgumentParser(description="Facial emotion recognition inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--model", type=str, default="b4", choices=["b1", "b4"], help="Model variant")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu, cuda, cuda:0, ...)")
    parser.add_argument("--threshold", type=float, default=0.9, help="Face detection confidence threshold")
    args = parser.parse_args()

    print(f"Loading {args.model.upper()} model on {args.device}...")
    predictor = EmotionPredictor(model_variant=args.model, device=args.device)

    print(f"Processing: {args.image}")
    results = predictor.predict_from_image(args.image, detection_threshold=args.threshold)

    if not results:
        print("No faces detected.")
        return

    for i, result in enumerate(results):
        print(f"\n--- Face {i + 1} ---")
        print("Expressions:")
        for emotion, prob in sorted(result.expressions.items(), key=lambda x: x[1], reverse=True):
            bar = "#" * int(prob * 40)
            print(f"  {emotion:12s} {prob:.3f} {bar}")
        print(f"Valence: {result.valence:.3f}")
        print(f"Arousal: {result.arousal:.3f}")


if __name__ == "__main__":
    main()
```

**Step 2: Create README.md**

```markdown
# GRADA Emotion Recognition

Facial emotion recognition using pre-trained EfficientNet-B1 and B4 models.
Supports 8-class expression classification and valence-arousal regression.

## Setup

```bash
make install
```

This runs `poetry install` and sets up all dependencies.

## Quick Start

### From Python

```python
from grada_emotion import EmotionPredictor

predictor = EmotionPredictor(model_variant="b4", device="cpu")

# From a raw image (with automatic face detection)
results = predictor.predict_from_image("photo.jpg")
for result in results:
    print(result.expressions)   # {'Neutral': 0.82, 'Happiness': 0.05, ...}
    print(result.valence)       # 0.12
    print(result.arousal)       # -0.34

# From a pre-cropped face image
import numpy as np
from PIL import Image
face = np.array(Image.open("cropped_face.jpg"))
result = predictor.predict_from_face(face)
```

### From CLI

```bash
# Run inference on an image
poetry run python examples/inference_example.py --image photo.jpg

# Use B1 model instead of B4
poetry run python examples/inference_example.py --image photo.jpg --model b1

# Use GPU
poetry run python examples/inference_example.py --image photo.jpg --device cuda
```

## Expression Classes

| Index | Emotion   |
|-------|-----------|
| 0     | Neutral   |
| 1     | Happiness |
| 2     | Sadness   |
| 3     | Surprise  |
| 4     | Fear      |
| 5     | Disgust   |
| 6     | Anger     |
| 7     | Contempt  |

> **Note:** This ordering follows the EmotionRecognition training convention,
> NOT the AffWild2 ordering (which uses Neutral, Anger, Disgust, Fear,
> Happiness, Sadness, Surprise, Other).

## Models

| Model | Input Size | Weights File | Size |
|-------|-----------|-------------|------|
| EfficientNet-B1 | 240x240 | `affective_static_efficientNet_b1.pth` | ~27 MB |
| EfficientNet-B4 | 380x380 | `affective_static_efficientNet_b4.pth` | ~70 MB |

Both models output:
- **Expression classification**: 8-class softmax probabilities
- **Valence-Arousal regression**: 2D continuous values
- **Embeddings**: 256-dimensional face representation

## Preprocessing

Images are preprocessed exactly as during training:
1. **Aspect-ratio resize**: longest side scaled to target size (240 for B1, 380 for B4), shorter side padded with black
2. **ImageNet normalization**: mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)

## Running Tests

```bash
poetry run pytest -v
```

## License

Apache 2.0
```

**Step 3: Verify example runs**

```bash
poetry run python examples/inference_example.py --help
```
Expected: help text printed without errors.

**Step 4: Run full test suite**

```bash
poetry run pytest -v
```
Expected: all tests pass.

**Step 5: Lint**

```bash
poetry run ruff check .
poetry run ruff format .
```

**Step 6: Commit**

```bash
git add examples/ README.md
git commit -m "docs: add inference example script and README"
```

---

### Task 7: Final integration and push

**Step 1: Run full test suite one more time**

```bash
poetry run pytest -v
```

**Step 2: Create GitHub repo and push**

```bash
gh repo create GRADA_emotion --public --hostname github.com --source . --push
```

Or if the repo already exists:
```bash
git remote add origin git@github.com:DresvyanskiyDenis/GRADA_emotion.git
git push -u origin feature/initial-setup
```

**Step 3: Create PR or merge to main**

```bash
gh pr create --title "feat: initial GRADA emotion recognition library" \
  --body "Self-contained library for facial emotion recognition with EfficientNet-B1/B4 models."
```
