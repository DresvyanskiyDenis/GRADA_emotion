"""High-level emotion prediction API."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image

from grada_emotion.face_detection import detect_and_crop_faces
from grada_emotion.models import load_model
from grada_emotion.preprocessing import preprocess_face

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
    """Result of emotion prediction for a single face."""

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
    """

    def __init__(
        self,
        model_variant: str = "b4",
        device: str = "cpu",
        weights_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.model_variant = model_variant
        self.device = device
        self.model = load_model(
            variant=model_variant, device=device, weights_path=weights_path
        )

    def predict_from_face(
        self, face_image: Union[np.ndarray, torch.Tensor]
    ) -> PredictionResult:
        """Predict emotions from a pre-cropped face image.

        Args:
            face_image: Face image as numpy array (H, W, 3) or
                torch.Tensor (C, H, W).
        """
        preprocessed = preprocess_face(face_image, self.model_variant)
        batch = preprocessed.unsqueeze(0).to(self.device)

        with torch.no_grad():
            # Extract embeddings by running through internal layers
            x = self.model.model(batch)
            x = self.model.dropout_after_pretrained(x)
            x = self.model.embeddings_layer(x)
            x = self.model.batchnorm(x)
            x = self.model.activation_embeddings(x)
            embedding = x.cpu().numpy().squeeze()

            cls_out = self.model.classifier(x)
            reg_out = self.model.regression(x)

        probs = torch.softmax(cls_out, dim=-1).cpu().numpy().squeeze()
        expressions = {
            label: float(probs[i]) for i, label in enumerate(EMOTION_LABELS)
        }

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
        """
        if isinstance(image, (str, Path)):
            img_array = np.array(Image.open(image).convert("RGB"))
        else:
            img_array = image

        faces = detect_and_crop_faces(img_array, threshold=detection_threshold)
        return [self.predict_from_face(face) for face in faces]
