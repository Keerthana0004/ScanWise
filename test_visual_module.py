import pickle
import numpy as np
from visual_module import VisualQRScanner

# Load a sample image from the dataset
print("Loading a sample for testing...")
with open('qr_codes_29.pkl', 'rb') as f:
    X_raw = pickle.load(f)

# Pick a random sample
sample_img = X_raw[6547] 
print(f"Sample shape: {sample_img.shape}")

# Initialize Scanner
print("Initializing VisualQRScanner...")
scanner = VisualQRScanner()

# Predict
print("Predicting Maliciousness Score...")
score = scanner.predict_score(sample_img)
print(f"Visual Maliciousness Score: {score:.4f}")

if 0.0 <= score <= 1.0:
    print("SUCCESS: Module is working correctly.")
else:
    print("FAILURE: Score out of range.")
