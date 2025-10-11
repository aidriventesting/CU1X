import os
import sys
import types
import numpy as np
from PIL import Image


"""Unit tests for CU-1 detector with lightweight stubs.

To avoid polluting integration tests, we only install heavy-module stubs when
RUN_CU1_INTEGRATION is not enabled.
"""

# --- Stub heavy third-party modules before importing the library (only when not running integration) ---
if os.getenv("RUN_CU1_INTEGRATION", "0") not in {"1", "true", "True"}:
    # Stub rfdetr.detr.RFDETRMedium
    fake_rfdetr = types.ModuleType("rfdetr")
    fake_rfdetr_detr = types.ModuleType("rfdetr.detr")

    class _FakeRFDETRMedium:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, image, threshold=0.35):
            # Default empty predictions; individual tests can monkeypatch CU1Detector.model
            return types.SimpleNamespace(
                xyxy=np.zeros((0, 4), dtype=float),
                confidence=np.zeros((0,), dtype=float),
                class_id=np.zeros((0,), dtype=int),
            )

    fake_rfdetr_detr.RFDETRMedium = _FakeRFDETRMedium
    sys.modules["rfdetr"] = fake_rfdetr
    sys.modules["rfdetr.detr"] = fake_rfdetr_detr

    # Stub easyocr.Reader
    fake_easyocr = types.ModuleType("easyocr")

    class _FakeEasyOCRReader:
        def __init__(self, *args, **kwargs):
            pass

        def readtext(self, img, detail=0):
            return []

    fake_easyocr.Reader = _FakeEasyOCRReader
    sys.modules["easyocr"] = fake_easyocr

    # Stub transformers.BlipProcessor / BlipForConditionalGeneration
    fake_transformers = types.ModuleType("transformers")

    class _FakeBlipProcessor:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def __call__(self, *args, **kwargs):
            # mimic return_tensors="pt" behavior
            return {"pixel_values": np.zeros((1, 3, 224, 224), dtype=float)}

        def decode(self, ids, skip_special_tokens=True):
            return "fake caption"

    class _FakeBlipForConditionalGeneration:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def to(self, *args, **kwargs):
            return self

        def generate(self, *args, **kwargs):
            return [[101, 102]]

    fake_transformers.BlipProcessor = _FakeBlipProcessor
    fake_transformers.BlipForConditionalGeneration = _FakeBlipForConditionalGeneration
    sys.modules["transformers"] = fake_transformers


# Now safe to import the module under test
import cu1_detector as mod


class _FakeDetections:
    def __init__(self, boxes, scores, class_ids):
        self.xyxy = np.array(boxes, dtype=float)
        self.confidence = np.array(scores, dtype=float)
        self.class_id = np.array(class_ids, dtype=int)


class _FakeModel:
    def __init__(self, boxes, scores, class_ids):
        self._det = _FakeDetections(boxes, scores, class_ids)

    def predict(self, image, threshold=0.35):
        return self._det


def _noop_load_detection_model(self):
    # Prevent heavy model loading on __init__
    self.model = _FakeModel(
        boxes=[[10, 10, 50, 40], [60, 20, 120, 80]],
        scores=[0.9, 0.75],
        class_ids=[0, 4],  # button, image
    )


def test_predict_basic(monkeypatch):
    monkeypatch.setattr(mod.CU1Detector, "_load_detection_model", _noop_load_detection_model)
    detector = mod.CU1Detector(enable_ocr=False, enable_blip=False)

    # Use a simple black image
    img = np.zeros((100, 150, 3), dtype=np.uint8)
    results = detector.predict(img, confidence_threshold=0.2, extract_content=False)

    assert isinstance(results, list)
    assert len(results) == 2
    assert results[0]["class_name"] == "button"
    assert results[1]["class_name"] == "image"
    assert set(results[0]["box"].keys()) == {"x1", "y1", "x2", "y2"}


def test_get_predictions_json(monkeypatch):
    monkeypatch.setattr(mod.CU1Detector, "_load_detection_model", _noop_load_detection_model)
    detector = mod.CU1Detector(enable_ocr=False, enable_blip=False)

    img = np.zeros((80, 120, 3), dtype=np.uint8)
    out = detector.get_predictions_json(img, confidence_threshold=0.2, extract_content=False)

    assert "detections" in out and isinstance(out["detections"], list)
    assert out["total_detections"] == 2
    assert out["image_size"] == {"width": 120, "height": 80}


def test_get_prediction_image_pil_and_numpy(monkeypatch):
    monkeypatch.setattr(mod.CU1Detector, "_load_detection_model", _noop_load_detection_model)
    detector = mod.CU1Detector(enable_ocr=False, enable_blip=False)

    img = np.zeros((60, 90, 3), dtype=np.uint8)
    pil_img = detector.get_prediction_image(img, extract_content=False, return_format="pil")
    assert isinstance(pil_img, Image.Image)

    np_img = detector.get_prediction_image(img, extract_content=False, return_format="numpy")
    assert isinstance(np_img, np.ndarray)
    assert np_img.shape[:2] == (60, 90)


def test_extract_content_ocr(monkeypatch):
    monkeypatch.setattr(mod.CU1Detector, "_load_detection_model", _noop_load_detection_model)

    # Fake OCR loader to inject a reader returning known text
    def _fake_load_ocr(self):
        class _R:
            def readtext(self, img, detail=0):
                return ["Hello", "World"]

        self.ocr_reader = _R()

    monkeypatch.setattr(mod.CU1Detector, "_load_ocr", _fake_load_ocr)

    detector = mod.CU1Detector(enable_ocr=True, enable_blip=False)
    cropped = np.zeros((10, 10, 3), dtype=np.uint8)
    text = detector._extract_content(cropped, "text")
    assert text == "Hello World"


def test_extract_content_blip_when_no_text(monkeypatch):
    monkeypatch.setattr(mod.CU1Detector, "_load_detection_model", _noop_load_detection_model)

    # OCR returns empty to force BLIP path
    def _fake_load_ocr_empty(self):
        class _R:
            def readtext(self, img, detail=0):
                return []

        self.ocr_reader = _R()

    # BLIP loader injects fakes with stable output
    def _fake_load_blip(self):
        class _P:
            def __call__(self, *args, **kwargs):
                return {"pixel_values": np.zeros((1, 3, 224, 224), dtype=float)}

            def decode(self, ids, skip_special_tokens=True):
                return "a small icon"

        class _M:
            def to(self, *args, **kwargs):
                return self

            def generate(self, *args, **kwargs):
                return [[1, 2, 3]]

        self.blip_processor = _P()
        self.blip_model = _M()

    monkeypatch.setattr(mod.CU1Detector, "_load_ocr", _fake_load_ocr_empty)
    monkeypatch.setattr(mod.CU1Detector, "_load_blip", _fake_load_blip)

    detector = mod.CU1Detector(enable_ocr=True, enable_blip=True)
    cropped = np.zeros((12, 12, 3), dtype=np.uint8)
    text = detector._extract_content(cropped, "image")
    assert text.startswith("[Icon: ")
    assert "a small icon" in text


