"""Tests for EmotionPredictor high-level API."""

import numpy as np
import torch

from grada_emotion.predictor import EMOTION_LABELS, EmotionPredictor, PredictionResult


def test_emotion_labels_order():
    assert EMOTION_LABELS == [
        "Neutral",
        "Happiness",
        "Sadness",
        "Surprise",
        "Fear",
        "Disgust",
        "Anger",
        "Contempt",
    ]


def test_prediction_result_structure():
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
    predictor = EmotionPredictor(model_variant="b1", device="cpu")
    face = np.random.randint(0, 255, (120, 100, 3), dtype=np.uint8)
    result = predictor.predict_from_face(face)
    assert len(result.expressions) == 8
    assert all(label in result.expressions for label in EMOTION_LABELS)
    assert isinstance(result.valence, float)
    assert isinstance(result.arousal, float)
    assert result.embedding.shape == (256,)


def test_predictor_predict_from_face_b4():
    predictor = EmotionPredictor(model_variant="b4", device="cpu")
    face = np.random.randint(0, 255, (120, 100, 3), dtype=np.uint8)
    result = predictor.predict_from_face(face)
    assert len(result.expressions) == 8
    assert isinstance(result.valence, float)
    assert isinstance(result.arousal, float)
