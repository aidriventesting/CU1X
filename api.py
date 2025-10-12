"""
REST API for CU-1 UI Element Detector

This module provides a FastAPI-based REST API for UI element detection.
For web interface, see gradio_ui.py
"""

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import torch
from typing import Optional
import base64
import numpy as np
import cv2
import easyocr
from cu1_detector import CU1Detector

# Create FastAPI app
app = FastAPI(
    title="CU-1 UI Element Detector API",
    description="Detect and classify UI elements in screenshots",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """API root endpoint with documentation"""
    return {
        "name": "CU-1 UI Element Detector API",
        "version": "1.0.0",
        "endpoints": {
            "/detect": "POST - Detect UI elements in an image",
            "/health": "GET - Health check",
            "/docs": "GET - Interactive API documentation"
        },
        "example": {
            "curl": """curl -X POST "http://localhost:8000/detect" \\
  -F "image=@screenshot.png" \\
  -F "confidence_threshold=0.35" \\
  -F "enable_clip=true" \\
  -F "enable_ocr=true" """
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }


@app.post("/detect")
async def detect_ui_elements(
    image: UploadFile = File(..., description="Image file to process"),
    confidence_threshold: float = Form(0.35, description="Detection confidence threshold (0.1-0.9)"),
    enable_clip: bool = Form(False, description="Enable CLIP classification"),
    enable_ocr: bool = Form(True, description="Enable OCR text extraction"),
    enable_blip: bool = Form(False, description="Enable BLIP visual description for icons"),
    blip_scope: str = Form("icons", description="BLIP scope: icons | all"),
    ocr_only: bool = Form(False, description="Run OCR across the full image and return OCR results only")
):
    """
    Detect UI elements in an uploaded image
    
    **Parameters:**
    - `image`: Image file (PNG, JPG, JPEG, WebP)
    - `confidence_threshold`: Detection sensitivity (0.1-0.9, default: 0.35)
    - `enable_clip`: Classify element types (default: false)
    - `enable_ocr`: Extract text content (default: true)
    
    **Returns:**
    ```json
    {
      "detections": [
        {
          "box": {"x1": 50, "y1": 100, "x2": 200, "y2": 150},
          "confidence": 0.79,
          "type": "button",
          "text": "Submit"
        }
      ],
      "total_detections": 1,
      "parameters": {...}
    }
    ```
    """
    try:
        # Validate confidence threshold
        if not 0.1 <= confidence_threshold <= 0.9:
            raise HTTPException(
                status_code=400,
                detail="confidence_threshold must be between 0.1 and 0.9"
            )
        
        # Read and validate image
        try:
            image_bytes = await image.read()
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image file: {str(e)}"
            )
        
        # OCR-only validation: ocr_only is exclusive
        if ocr_only and (enable_clip or enable_blip or enable_ocr):
            raise HTTPException(
                status_code=400,
                detail="When ocr_only=true, enable_clip, enable_blip, and enable_ocr must all be false"
            )

        # OCR-only path
        if ocr_only:
            reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
            img_np = np.array(pil_image)  # RGB
            # EasyOCR expects RGB np arrays; detail=1 returns quads, text, conf
            ocr_results = reader.readtext(img_np, detail=1)

            detections = []
            for entry in ocr_results:
                if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                    continue
                quad, text, conf = entry[0], entry[1], entry[2]
                if not isinstance(text, str) or not text.strip():
                    continue
                xs = [p[0] for p in quad]
                ys = [p[1] for p in quad]
                box = {
                    "x1": float(int(min(xs))),
                    "y1": float(int(min(ys))),
                    "x2": float(int(max(xs))),
                    "y2": float(int(max(ys)))
                }
                detections.append({
                    "box": box,
                    "confidence": float(conf) if conf is not None else 1.0,
                    "class_id": None,
                    "class_name": "",
                    "text": text.strip(),
                    "description": ""
                })

            # Annotate image with OCR boxes/text
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            for det in detections:
                x1 = int(det["box"]["x1"]) ; y1 = int(det["box"]["y1"]) ; x2 = int(det["box"]["x2"]) ; y2 = int(det["box"]["y2"]) 
                cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                text = det.get("text", "")
                if text:
                    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    ty = max(y1 - 10, th + 10)
                    cv2.rectangle(img_bgr, (x1, ty - th - bl - 4), (x1 + tw + 6, ty + bl - 4), (0, 180, 0), -1)
                    cv2.putText(img_bgr, text, (x1 + 3, ty - bl - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            ok, png_bytes = cv2.imencode(".png", img_bgr)
            if not ok:
                raise HTTPException(status_code=500, detail="Failed to encode annotated image")
            annotated_b64 = base64.b64encode(png_bytes.tobytes()).decode("ascii")

            return {
                "success": True,
                "detections": detections,
                "total_detections": len(detections),
                "image_size": {"width": pil_image.width, "height": pil_image.height},
                "annotated_image": {"mime": "image/png", "base64": annotated_b64},
                "parameters": {
                    "confidence_threshold": confidence_threshold,
                    "enable_clip": False,
                    "enable_ocr": False,
                    "enable_blip": False,
                    "blip_scope": None,
                    "ocr_only": True
                },
                "type_distribution": None
            }

        # Create detector with requested settings
        detector = CU1Detector(
            enable_clip=enable_clip,
            enable_ocr=enable_ocr,
            enable_blip=enable_blip
        )

        # Single-pass analysis
        analysis = detector.analyze(
            pil_image,
            confidence_threshold=confidence_threshold,
            extract_text=enable_ocr,
            use_clip=enable_clip,
            use_blip=enable_blip,
            merge_global_ocr=True,
            blip_scope=(blip_scope if blip_scope in {"icons", "all"} else "icons")
        )

        # Prepare detections JSON (with class empty if CLIP disabled)
        detections = []
        type_counts = {}
        for det in analysis["detections"]:
            class_id = det.get("class_id") if enable_clip else None
            class_name = det.get("class_name") if enable_clip else ""
            if enable_clip and class_name:
                type_counts[class_name] = type_counts.get(class_name, 0) + 1
            detections.append({
                "box": det["box"],
                "confidence": det["confidence"],
                "class_id": class_id,
                "class_name": class_name,
                "text": det.get("text", "") if enable_ocr else "",
                "description": det.get("description", "") if enable_blip else "",
            })

        # Generate annotated image (single pass reuse)
        annotated = detector.get_prediction_image(
            pil_image,
            confidence_threshold=confidence_threshold,
            extract_content=True,
            thickness=3,
            return_format="numpy",
            analysis=analysis
        )
        # Encode as base64 PNG
        img_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        ok, png_bytes = cv2.imencode(".png", img_bgr)
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode annotated image")
        annotated_b64 = base64.b64encode(png_bytes.tobytes()).decode("ascii")

        size = analysis["image_size"]
        return {
            "success": True,
            "detections": detections,
            "total_detections": len(detections),
            "image_size": size,
            "annotated_image": {
                "mime": "image/png",
                "base64": annotated_b64
            },
            "parameters": {
                "confidence_threshold": confidence_threshold,
                "enable_clip": enable_clip,
                "enable_ocr": enable_ocr,
                "enable_blip": enable_blip,
                "blip_scope": (blip_scope if enable_blip else None),
                "ocr_only": False,
            },
            "type_distribution": (type_counts if enable_clip else None)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        error_msg = f"Error during detection: {str(e)}"
        print(f"{error_msg}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=error_msg)


# Usage examples in docstring
"""
USAGE EXAMPLES
==============

1. Python (requests library):
   
   import requests
   
   response = requests.post(
       "http://localhost:8000/detect",
       files={"image": open("screenshot.png", "rb")},
       data={
           "confidence_threshold": 0.35,
           "enable_clip": True,
           "enable_ocr": True
       }
   )
   
   results = response.json()
   print(f"Found {results['total_detections']} elements")
   for det in results['detections']:
       print(f"- {det['type']}: {det.get('text', 'N/A')}")

2. cURL:
   
   curl -X POST "http://localhost:8000/detect" \\
     -F "image=@screenshot.png" \\
     -F "confidence_threshold=0.35" \\
     -F "enable_clip=true" \\
     -F "enable_ocr=true"

3. JavaScript (fetch):
   
   const formData = new FormData();
   formData.append('image', fileInput.files[0]);
   formData.append('confidence_threshold', 0.35);
   formData.append('enable_clip', true);
   formData.append('enable_ocr', true);
   
   fetch('http://localhost:8000/detect', {
     method: 'POST',
     body: formData
   })
   .then(response => response.json())
   .then(data => console.log(data));

RUNNING THE API
===============

Development:
  uvicorn api:app --reload --host 0.0.0.0 --port 8000

Production:
  uvicorn api:app --host 0.0.0.0 --port 8000 --workers 4

Docker:
  docker build -t cu1-api .
  docker run -p 8000:8000 cu1-api
"""

if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("🚀 Starting CU-1 UI Element Detector API")
    print("=" * 60)
    print("\n📡 API Endpoints:")
    print("  - Root: http://localhost:8000")
    print("  - Detect: http://localhost:8000/detect")
    print("  - Health: http://localhost:8000/health")
    print("  - Docs: http://localhost:8000/docs")
    print("\n" + "=" * 60)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )

