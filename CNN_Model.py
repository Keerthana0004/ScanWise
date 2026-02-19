import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# 1. Load Data
print("Loading data...")
with open('qr_codes_29.pkl', 'rb') as f:
    X_raw = pickle.load(f)
with open('qr_codes_29_labels.pkl', 'rb') as f:
    y = pickle.load(f)

# 2. Add Channel Dimension
# X_raw is (9987, 69, 69). We need (9987, 69, 69, 1) for Conv2D.
image_size = X_raw.shape[1]
print(f"Data shape is {X_raw.shape}. Expanding to include channel dimension...")

X_images = np.expand_dims(X_raw, axis=-1)

# Normalize if not already (assuming 0-255, scale to 0-1)
if X_images.max() > 1.0:
    X_images = X_images / 255.0

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X_images, y, test_size=0.2, random_state=42
)

# 4. Build CNN Model
model = Sequential([
    # Layer 1
    Conv2D(32, (3, 3), activation='relu', input_shape=(image_size, image_size, 1)),
    MaxPooling2D((2, 2)),
    
    # Layer 2
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    # Flatten
    Flatten(),
    
    # Dense Layers
    Dense(128, activation='relu'),
    Dropout(0.5), # Regularization
    Dense(1, activation='sigmoid') # Binary classification
])

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# 5. Train
print("\nStarting training...")
history = model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# 6. Evaluate
print("\n--- Evaluation on Test Set ---")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc * 100:.2f}%")

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
