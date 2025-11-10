"""
API Module - HTTP Layer

Thin FastAPI endpoints with no business logic.
All detection logic is delegated to the detection module.
"""

from api.endpoints import app

__all__ = ['app']

