"""
CU-1 UI Element Detector

A powerful UI element detection library for identifying and extracting
information from user interface screenshots.
"""

from .cu1_detector import (
    CU1Detector,
    predict,
    get_predictions_json,
    get_prediction_image,
    get_detector
)

__version__ = "1.0.0"
__all__ = [
    "CU1Detector",
    "predict",
    "get_predictions_json",
    "get_prediction_image",
    "get_detector"
]

