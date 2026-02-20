import numpy as np
import torch

from grada_emotion.preprocessing import preprocess_face, resize_image_saving_aspect_ratio


def test_resize_square_image():
    img = torch.randint(0, 255, (3, 100, 100), dtype=torch.uint8)
    result = resize_image_saving_aspect_ratio(img, expected_size=240)
    assert result.shape == (3, 240, 240)


def test_resize_landscape_image():
    img = torch.randint(0, 255, (3, 100, 200), dtype=torch.uint8)
    result = resize_image_saving_aspect_ratio(img, expected_size=240)
    assert result.shape == (3, 240, 240)


def test_resize_portrait_image():
    img = torch.randint(0, 255, (3, 200, 100), dtype=torch.uint8)
    result = resize_image_saving_aspect_ratio(img, expected_size=240)
    assert result.shape == (3, 240, 240)


def test_resize_numpy_input():
    img = np.random.randint(0, 255, (100, 200, 3), dtype=np.uint8)
    result = resize_image_saving_aspect_ratio(img, expected_size=240)
    assert isinstance(result, np.ndarray)
    assert result.shape == (240, 240, 3)


def test_preprocess_face_b1():
    img = torch.randint(0, 255, (3, 150, 200), dtype=torch.uint8)
    result = preprocess_face(img, model_variant="b1")
    assert result.shape == (3, 240, 240)
    assert result.dtype == torch.float32


def test_preprocess_face_b4():
    img = torch.randint(0, 255, (3, 150, 200), dtype=torch.uint8)
    result = preprocess_face(img, model_variant="b4")
    assert result.shape == (3, 380, 380)
    assert result.dtype == torch.float32
