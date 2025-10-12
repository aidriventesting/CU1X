"""
CU-1 UI Element Detector - Main Application Entry Point

This module provides a unified entry point to run the detector in different modes:
- Gradio Web UI (default)
- FastAPI REST API
- Both simultaneously

Usage:
    python app.py                    # Run Gradio UI (default)
    python app.py --mode gradio      # Run Gradio UI
    python app.py --mode api         # Run FastAPI REST API
    python app.py --mode both        # Run both UI and API

For direct access:
    python gradio_ui.py              # Gradio UI only
    python api.py                    # FastAPI only
"""

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import argparse
import sys
from pathlib import Path


def run_gradio():
    """Launch Gradio web interface"""
    print("\n" + "=" * 60)
    print("🎨 Starting Gradio Web Interface")
    print("=" * 60)
    print("\n📱 Access the UI at: http://localhost:7860")
    print("=" * 60 + "\n")
    
    from gradio_ui import create_gradio_interface
    demo = create_gradio_interface()
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )


def run_api():
    """Launch FastAPI REST API"""
    print("\n" + "=" * 60)
    print("🚀 Starting FastAPI REST API")
    print("=" * 60)
    print("\n📡 API Endpoints:")
    print("  - Root: http://localhost:8000")
    print("  - Detect: http://localhost:8000/detect")
    print("  - Health: http://localhost:8000/health")
    print("  - Docs: http://localhost:8000/docs")
    print("=" * 60 + "\n")
    
    import uvicorn
    from api import app
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )


def run_both():
    """Launch both Gradio and FastAPI in separate processes"""
    import multiprocessing
    
    print("\n" + "=" * 60)
    print("🚀 Starting Both UI and API")
    print("=" * 60)
    print("\n📱 Gradio UI: http://localhost:7860")
    print("📡 FastAPI: http://localhost:8000")
    print("📖 API Docs: http://localhost:8000/docs")
    print("\nPress Ctrl+C to stop both servers")
    print("=" * 60 + "\n")
    
    # Start API in separate process
    api_process = multiprocessing.Process(target=run_api)
    api_process.start()
    
    try:
        # Run Gradio in main process
        run_gradio()
    except KeyboardInterrupt:
        print("\n\n🛑 Shutting down...")
    finally:
        api_process.terminate()
        api_process.join()
        print("✅ All servers stopped")


def main():
    """Main entry point with argument parsing"""
    parser = argparse.ArgumentParser(
        description="CU-1 UI Element Detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python app.py                    # Run Gradio UI (default)
  python app.py --mode gradio      # Run Gradio UI
  python app.py --mode api         # Run FastAPI REST API
  python app.py --mode both        # Run both UI and API
  
Direct access:
  python gradio_ui.py              # Gradio UI only
  python api.py                    # FastAPI only
        """
    )
    
    parser.add_argument(
        "--mode",
        choices=["gradio", "api", "both"],
        default="gradio",
        help="Application mode (default: gradio)"
    )
    
    args = parser.parse_args()
    
    # ASCII Art Banner
    print("""
╔═══════════════════════════════════════════════════════════╗
║                                                           ║
║         CU-1 UI Element Detector                          ║
║         Powered by RF-DETR + CLIP + OCR                   ║
║                                                           ║
╚═══════════════════════════════════════════════════════════╝
    """)
    
    # Route to appropriate mode
    if args.mode == "gradio":
        run_gradio()
    elif args.mode == "api":
        run_api()
    elif args.mode == "both":
        run_both()


if __name__ == "__main__":
    main()
