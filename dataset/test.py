import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path(__file__).resolve().parents[1] / ".cache/matplotlib").resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import tensorflow as tf

from deepfake_detector import build_model


model = build_model()
print("Deepfake Project Environment Ready")
print(f"OpenCV: {cv2.__version__}")
print(f"TensorFlow: {tf.__version__}")
print(f"Model output shape: {model.output_shape}")
