"""
API Server Entry Point

Starts the FastAPI server for UI element detection.

Usage:
    python app_api.py

The API will be available at:
    - Root: http://localhost:8000
    - Detect endpoint: http://localhost:8000/detect
    - Health check: http://localhost:8000/health
    - Interactive docs: http://localhost:8000/docs
"""

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import uvicorn
from api.endpoints import app


def main():
    """Start the API server"""
    print("=" * 70)
    print("🚀 CU-1 UI Element Detector - API Server")
    print("=" * 70)
    print("\n📐 Architecture:")
    print("  RF-DETR: Detects UI elements (single class)")
    print("  CLIP:    Classifies elements into 6 types")
    print("  OCR:     Extracts text content")
    print("  BLIP:    Generates visual descriptions")
    print("\n📡 API Endpoints:")
    print("  - Root:   http://localhost:8000")
    print("  - Detect: http://localhost:8000/detect")
    print("  - Health: http://localhost:8000/health")
    print("  - Docs:   http://localhost:8000/docs")
    print("\n💡 Tip: The Gradio UI connects to this API")
    print("  Run 'python app_ui.py' in another terminal")
    print("=" * 70 + "\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )


if __name__ == "__main__":
    main()

