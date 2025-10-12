"""
REST API for CU-1 UI Element Detector

This module provides a FastAPI-based REST API for UI element detection.
For web interface, see gradio_ui.py
"""

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import torch
from typing import Optional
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
    enable_ocr: bool = Form(True, description="Enable OCR text extraction")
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
        
        # Create detector with requested settings
        detector = CU1Detector(
            enable_clip=enable_clip,
            enable_ocr=enable_ocr,
            enable_blip=False
        )
        
        # Get predictions
        results = detector.predict(
            pil_image,
            confidence_threshold=confidence_threshold,
            extract_content=enable_ocr
        )
        
        # Reformat for API response
        simplified_results = []
        for det in results:
            simplified_det = {
                "box": det["box"],
                "confidence": det["confidence"]
            }
            
            # Add type
            if enable_clip:
                simplified_det["type"] = det["class_name"]
            else:
                simplified_det["type"] = "interactive_element"
            
            # Add text content if available
            if enable_ocr and "content" in det:
                simplified_det["text"] = det["content"]
            
            simplified_results.append(simplified_det)
        
        # Type distribution if CLIP enabled
        type_distribution = None
        if enable_clip:
            type_counts = {}
            for det in simplified_results:
                t = det["type"]
                type_counts[t] = type_counts.get(t, 0) + 1
            type_distribution = type_counts
        
        return {
            "success": True,
            "detections": simplified_results,
            "total_detections": len(simplified_results),
            "parameters": {
                "confidence_threshold": confidence_threshold,
                "enable_clip": enable_clip,
                "enable_ocr": enable_ocr
            },
            "type_distribution": type_distribution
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

