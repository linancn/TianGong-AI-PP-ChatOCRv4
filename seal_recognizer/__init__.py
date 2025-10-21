"""Seal recognition helper built on PaddleOCR PP-ChatOCRv4 pipeline."""

from .pipeline import SealRecognizer, recognize_seals

__all__ = ["SealRecognizer", "recognize_seals"]
