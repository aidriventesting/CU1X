"""
UI Module - Gradio Interface

Provides reusable Gradio interface components for different deployment modes:
- shared_interface: Reusable UI factory
- detection_wrapper: Backend-agnostic detection functions
- gradio_interface: Service-oriented mode (API client)
"""

from ui.gradio_interface import create_gradio_interface
from ui.shared_interface import create_interface
from ui.detection_wrapper import detect_with_service, detect_with_api

__all__ = ['create_gradio_interface', 'create_interface', 'detect_with_service', 'detect_with_api']
