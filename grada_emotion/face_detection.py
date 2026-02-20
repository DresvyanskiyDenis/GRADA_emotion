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
        image: Input image as numpy array (H, W, 3) RGB, or path to image file.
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
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(img_array.shape[1], x2)
        y2 = min(img_array.shape[0], y2)
        face_crop = img_array[y1:y2, x1:x2]
        if face_crop.size > 0:
            faces.append(face_crop)

    return faces
