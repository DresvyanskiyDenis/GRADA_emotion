# GRADA Emotion Recognition Library — Design Document

## Purpose

Self-contained Python library for facial emotion recognition using pre-trained
EfficientNet-B1 and B4 models. Provides both expression classification (8 classes)
and valence-arousal regression. Includes face detection via RetinaFace for
end-to-end inference from raw images.

Target audience: former colleagues who need to use Denis's trained models
without digging through scattered repos.

## Architecture

### Package Structure

```
GRADA_emotion/
  grada_emotion/
    __init__.py              # version, public API exports
    models.py                # Modified_EfficientNet_B1, Modified_EfficientNet_B4
    preprocessing.py         # resize_image_saving_aspect_ratio, ImageNet normalization
    face_detection.py        # RetinaFace wrapper
    predictor.py             # EmotionPredictor — high-level unified API
  weights/
    affective_static_efficientNet_b1.pth  (Git LFS)
    affective_static_efficientNet_b4.pth  (Git LFS)
  examples/
    inference_example.py     # end-to-end usage demo
  tests/
    test_models.py
    test_preprocessing.py
    test_predictor.py
  pyproject.toml
  Makefile                   # single `make install` target
  README.md
  .pre-commit-config.yaml
  .gitattributes             # LFS tracking for *.pth
```

### Model Architecture

Both models share the same pattern (ported from `datatools/pytorch_utils/models/CNN_models.py`):

1. Base `efficientnet_b1` or `efficientnet_b4` from torchvision (ImageNet pretrained)
2. Original classifier head replaced with `nn.Identity()`
3. Custom head:
   - `Dropout(0.1)`
   - `Linear(1280 for B1 / 1792 for B4, 256)` — embeddings layer
   - `BatchNorm1d(256)`
   - `Tanh()`
   - `Linear(256, 8)` — expression classification head
   - `Linear(256, 2)` — valence-arousal regression head

The model returns a tuple `(classification_output, regression_output)` when both
heads are present, or just embeddings when neither `num_classes` nor
`num_regression_neurons` is set.

### Expression Classes

**IMPORTANT**: The class order follows the EmotionRecognition repo, NOT AffWild2.

| Index | Abbrev | Emotion   |
|-------|--------|-----------|
| 0     | N      | Neutral   |
| 1     | H      | Happiness |
| 2     | Sa     | Sadness   |
| 3     | Su     | Surprise  |
| 4     | F      | Fear      |
| 5     | D      | Disgust   |
| 6     | A      | Anger     |
| 7     | C      | Contempt  |

Note: AffWild2 does not include Contempt and uses a different ordering.
The trained models include Contempt as the 8th class.

### Preprocessing Pipeline (Critical)

Exact replication of the training-time preprocessing
(from `datatools/pytorch_utils/models/input_preprocessing.py`):

1. **Aspect-ratio-preserving resize**: Resize the longest side to `expected_size`
   (240 for B1, 380 for B4), keeping aspect ratio. Pad the shorter dimension
   with black pixels to create a square image. Uses `PIL.Image.resize` with
   `BILINEAR` interpolation.

2. **ImageNet normalization**: Convert to float [0,1], then normalize with
   `mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`.

Skipping or altering this preprocessing will produce garbage predictions.

### Face Detection

RetinaFace (`retinaface` package) for detecting and cropping faces from raw images.
The detector returns bounding boxes; we crop, then pass through the preprocessing
pipeline above.

### High-Level API

```python
from grada_emotion import EmotionPredictor

predictor = EmotionPredictor(model_variant="b4", device="cpu")

# From pre-cropped face image (numpy array or path)
result = predictor.predict_from_face(face_image)
# result.expressions -> {"Neutral": 0.82, "Happiness": 0.05, ...}
# result.valence -> 0.12
# result.arousal -> -0.34
# result.embedding -> np.ndarray (256-dim)

# From raw image with automatic face detection
results = predictor.predict_from_image("photo.jpg")
# returns list of results, one per detected face
```

### Weight Files

- `affective_static_efficientNet_b1.pth` (~27 MB)
- `affective_static_efficientNet_b4.pth` (~70 MB)
- Tracked via Git LFS in `weights/` directory
- Loaded via `torch.load(path, map_location=device)` + `model.load_state_dict()`

### Dependencies

- `torch` >= 2.0
- `torchvision` >= 0.15
- `numpy`
- `Pillow`
- `retinaface`
- `pandas` (for data loading utilities)
- `ruff` (dev)
- `pytest` (dev)

### Makefile

Single target:
- `make install` — runs `poetry install` (installs all deps including dev)

All other commands documented in README as `poetry run python ...`.

### Testing

- `test_models.py` — verify model creation, forward pass shapes, weight loading
- `test_preprocessing.py` — verify resize output shapes, normalization ranges
- `test_predictor.py` — end-to-end prediction smoke test
