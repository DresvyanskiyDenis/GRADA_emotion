"""GRADA Emotion Recognition -- facial emotion recognition with EfficientNet models."""

__version__ = "0.1.0"

from grada_emotion.predictor import EMOTION_LABELS, EmotionPredictor, PredictionResult

__all__ = ["EmotionPredictor", "PredictionResult", "EMOTION_LABELS"]
