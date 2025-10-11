import os
import pytest
import numpy as np


pytestmark = pytest.mark.integration


def _integration_ready():
    # Guard to avoid heavy runs unless explicitly allowed
    if os.getenv("RUN_CU1_INTEGRATION", "0") not in {"1", "true", "True"}:
        return False

    try:
        import cu1_detector  # noqa: F401
    except Exception:
        return False

    # Ensure model file exists in project root
    model_path = os.path.join(os.path.dirname(__file__), "..", "model.pth")
    model_path = os.path.abspath(model_path)
    return os.path.isfile(model_path)


@pytest.mark.skipif(not _integration_ready(), reason="Integration prerequisites not met")
def test_predict_end_to_end():
    import cu1_detector as mod

    detector = mod.CU1Detector(model_path="model.pth", enable_ocr=False, enable_blip=False)
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    results = detector.predict(img, confidence_threshold=0.2, extract_content=False)

    assert isinstance(results, list)
    # Can't guarantee detections, but API should return a list of dicts
    for det in results:
        assert set(det.keys()) >= {"box", "confidence", "class_id", "class_name"}


@pytest.mark.skipif(not _integration_ready(), reason="Integration prerequisites not met")
def test_get_predictions_json_end_to_end():
    import cu1_detector as mod

    detector = mod.CU1Detector(model_path="model.pth", enable_ocr=False, enable_blip=False)
    img = np.zeros((128, 300, 3), dtype=np.uint8)
    out = detector.get_predictions_json(img, confidence_threshold=0.2, extract_content=False)

    assert set(out.keys()) == {"detections", "total_detections", "image_size"}
    assert out["image_size"] == {"width": 300, "height": 128}


@pytest.mark.skipif(not _integration_ready(), reason="Integration prerequisites not met")
def test_google_page_predictions():
    # Run real inference on the Google homepage screenshot and validate results
    from pathlib import Path
    import cu1_detector as mod

    img_path = Path(__file__).parent / "google_page.png"
    assert img_path.exists(), "Test asset missing: tests/google_page.png"

    detector = mod.CU1Detector(model_path="model.pth", enable_ocr=True, enable_blip=True)
    detections = detector.predict(str(img_path), confidence_threshold=0.35, extract_content=True)

    assert isinstance(detections, list)
    assert len(detections) == 17

    contents = [d.get("content", "") for d in detections if isinstance(d, dict)]
    assert any("google" in (c or "").lower() for c in contents), "Expected at least one detection content to include 'Google'"

