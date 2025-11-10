"""
Hugging Face Spaces Entry Point

This file is specifically for deploying to Hugging Face Spaces.
It uses the detection service directly (no API layer) since HF Spaces
runs as a single process.

For local development with service-oriented architecture, use:
    - python app_api.py (API server)
    - python app_ui.py (UI client)

For Hugging Face Spaces deployment:
    - This file runs automatically
"""

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

# Use shared UI components (eliminates code duplication)
from ui.shared_interface import create_interface
from ui.detection_wrapper import detect_with_service


def main():
    """Main entry point for HF Spaces"""
    demo = create_interface(
        detection_fn=detect_with_service,
        title_suffix="Hugging Face Spaces Mode",
        show_api_info=False
    )
    demo.queue().launch()


if __name__ == "__main__":
    main()
