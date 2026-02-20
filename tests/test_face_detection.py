import numpy as np

from grada_emotion.face_detection import detect_and_crop_faces


def test_detect_and_crop_returns_list():
    """Should return a list (possibly empty) of cropped face arrays."""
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
