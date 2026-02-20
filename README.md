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
