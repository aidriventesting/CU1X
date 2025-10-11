---
title: CU 1
emoji: 🏢
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.47.2
app_file: app.py
pinned: false
license: mit
models:
  - racineai/CU-1
---

# CU-1 UI Element Detector

An upgraded version of the CU-1 model for detecting UI elements in screenshots. This enhanced version includes text extraction and icon description capabilities.

## Features

- Detects 8 types of UI elements: button, field, heading, iframe, image, label, link, text
- Extracts text content using EasyOCR
- Describes icons and images using BLIP
- Draws annotated bounding boxes with confidence scores and content
- Can be used as a Python library or web application
- Gradio web interface for easy testing

## Installation

```bash
pip install -r requirements.txt
```

Ensure `model.pth` is in the root directory.

## Usage

### Web Application

Run the Gradio interface:

```bash
python app.py
```

### As a Library

Add as a git submodule:

```bash
git submodule add <repository-url> CU-1
```

Basic usage:

```python
from cu1_detector import CU1Detector

detector = CU1Detector()

# Get predictions
results = detector.predict("screenshot.png")
for det in results:
    print(f"{det['class_name']}: {det['content']}")

# Get JSON format
json_results = detector.get_predictions_json("screenshot.png")

# Get annotated image
annotated_image = detector.get_prediction_image("screenshot.png")
annotated_image.save("output.png")
```

## API Methods

**`predict(image, confidence_threshold=0.35, extract_content=True)`**
Returns list of detections with box coordinates, confidence, class, and content.

**`get_predictions_json(image, confidence_threshold=0.35, extract_content=True)`**
Returns JSON-formatted results with detections and metadata.

**`get_prediction_image(image, confidence_threshold=0.35, extract_content=True, thickness=3)`**
Returns annotated image with bounding boxes drawn.

## Output Format

```python
{
  "box": {"x1": 120, "y1": 50, "x2": 200, "y2": 80},
  "confidence": 0.92,
  "class_name": "button",
  "content": "Submit"
}
```

## Models

- RF-DETR for UI element detection
- EasyOCR for text extraction
- BLIP for icon description

## Testing

Unit tests (fast; heavy deps mocked):

```bash
pip install pytest
pytest -q -m "not integration"
```

Integration tests (use real model; requires `model.pth` and opt-in):

```bash
export RUN_CU1_INTEGRATION=1
pytest -q -m integration
```

## License

MIT
