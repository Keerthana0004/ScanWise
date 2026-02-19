import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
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

# 4. Data Augmentation
print("Setting up Data Augmentation...")
datagen = ImageDataGenerator(
    rotation_range=10,      # Random rotation between -10 and 10 degrees
    width_shift_range=0.1,  # Random horizontal shift
    height_shift_range=0.1, # Random vertical shift
    zoom_range=0.1,         # Random zoom
    horizontal_flip=True,   # Random horizontal flip
    fill_mode='nearest'
)
datagen.fit(X_train)

# 5. Build Lighter CNN Model (Faster)
model = Sequential([
    # Layer 1
    Conv2D(16, (3, 3), activation='relu', padding='same', input_shape=(image_size, image_size, 1)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    
    # Layer 2
    Conv2D(32, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    
    # Layer 3
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    
    # Flatten
    Flatten(),
    
    # Dense Layers
    Dense(64, activation='relu'), # Reduced from 256
    Dropout(0.5),
    
    Dense(1, activation='sigmoid')
])

# Standard Adam
optimizer = 'adam'

model.compile(optimizer=optimizer,
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# 6. Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5, # Reduced patience
    restore_best_weights=True,
    verbose=1
)

# 7. Train with Generator
print("\nStarting training (Fast Mode)...")
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=64), # Increased batch size
    epochs=20, # Reduced epochs
    validation_data=(X_test, y_test),
    callbacks=[early_stopping],
    verbose=1
)

# 8. Evaluate
print("\n--- Evaluation on Test Set ---")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc * 100:.2f}%")

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
