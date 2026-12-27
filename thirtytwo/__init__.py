"""Thirty Two: caries, deep caries, periapical lesions and impacted teeth on panoramic dental X-rays.

core       DENTEX parsing, tooth crops, box fusion and metrics, shared by everything else
twinarch   the tooth classifier: model, dataset, training, prediction
training   the whole study, from the raw dataset to the result tables (python -m thirtytwo.training)
*.py       the app: the final system for one X-ray (pipeline.py), the web server and the command line
"""
import os
from pathlib import Path

# No telemetry and no surprise downloads: ultralytics sends usage events when it is online (settings 'sync'), and
# YOLO_OFFLINE turns that off before ultralytics is imported. The weights come from assets/ only.
os.environ.setdefault('YOLO_OFFLINE', '1')
os.environ.setdefault('YOLO_VERBOSE', 'False')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

ROOT = Path(__file__).resolve().parent.parent

__version__ = '1.0.0'
