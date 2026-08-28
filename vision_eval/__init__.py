"""Shared evaluation utilities for all ALDPM vision detectors."""

from .coco_detection import CocoDetectionEvaluator, ImageRecord

__all__ = ["CocoDetectionEvaluator", "ImageRecord"]
