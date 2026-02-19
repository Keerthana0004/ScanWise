import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os
import time

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# 1. Load Data
print("Loading data...")
with open('qr_codes_29.pkl', 'rb') as f:
    X_raw = pickle.load(f)
with open('qr_codes_29_labels.pkl', 'rb') as f:
    y = pickle.load(f)

# 2. Preprocess for VGG16
# VGG16 expects (samples, H, W, 3)
# Our data is (samples, 69, 69) - need to add channel and repeat to 3 channels
samples = X_raw.shape[0]
image_size = X_raw.shape[1] # 69

print(f"Original shape: {X_raw.shape}")
print("Converting to 3-channel RGB for VGG16...")

# Expand dims to (samples, 69, 69, 1)
X_images = np.expand_dims(X_raw, axis=-1)

# Repeat to (samples, 69, 69, 3)
X_rgb = np.repeat(X_images, 3, axis=-1)

# Ensure data types are correct for preprocess_input (float32)
# VGG16 preprocess_input expects 0-255 unscaled usually, but let's check input range.
# If input is already 0-255 int, cast to float.
X_rgb = X_rgb.astype('float32')

# Verify range
print(f"Data Max: {X_rgb.max()}, Min: {X_rgb.min()}")

# Apply VGG16 specific preprocessing
# This does mean subtraction etc.
print("Applying VGG16 preprocessing...")
X_preprocessed = preprocess_input(X_rgb)

# 3. Feature Extraction
print("Loading VGG16 (ImageNet weights, no top)...")
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(image_size, image_size, 3))

print("Extracting features (this may take a moment)...")
start_time = time.time()
# Predict returns (samples, h, w, filters)
features = base_model.predict(X_preprocessed, batch_size=32, verbose=1)
extraction_time = time.time() - start_time
print(f"Feature extraction took {extraction_time:.2f} seconds.")
print(f"Feature shape: {features.shape}")

# Flatten features for XGBoost
# e.g., (samples, 2, 2, 512) -> (samples, 2048)
features_flattened = features.reshape(samples, -1)
print(f"Flattened feature shape: {features_flattened.shape}")

# 4. Train XGBoost on Deep Features
print("\n--- Training XGBoost on VGG16 Features ---")
X_train, X_test, y_train, y_test = train_test_split(
    features_flattened, y, test_size=0.2, random_state=42
)

xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

start_train = time.time()
xgb.fit(X_train, y_train)
train_time = time.time() - start_train
print(f"XGBoost training took {train_time:.2f} seconds.")

# 5. Evaluate
y_pred = xgb.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nFinal Test Accuracy: {acc * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
