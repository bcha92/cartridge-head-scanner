"""
Cartridge Case Head Scan Automated Segmentation & Masking Tool
--------------------------------------------------------------
Detects the primer cup boundary and segments key forensic regions on spent cartridge case head scans:

  1. Breech-face impression (Red)
  2. Aperture shear heuristic (Green)
  3. Firing pin shear rim (Purple)
  4. Firing pin impression (Light Blue)
  5. Firing pin drag / eccentricity vector (Dark/Arrow Blue)

Outputs side-by-side comparison images (Original vs. Masked) for review.

NOTICE! Ensure dependencies listed in "requirements.txt" were properly installed (see README.md) before running this script
"""

# Import libraries

import argparse
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Input image file extension support

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# 

print("Hello World")