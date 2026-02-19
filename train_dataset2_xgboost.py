import os
import numpy as np
import time
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from PIL import Image

# Configuration
DATA_DIR = 'dataset2_processed/69x69'
CATEGORIES = ['benign', 'malicious']
IMG_SIZE = 69
FLAT_DIM = IMG_SIZE * IMG_SIZE

def load_data():
    print("Loading data from disk...")
    start_time = time.time()
    
    # 1. Count Total Images
    total_images = 0
    file_map = [] # (label, filepath)
    
    for label_name in CATEGORIES:
        path = os.path.join(DATA_DIR, label_name)
        if not os.path.exists(path):
            print(f"Directory not found: {path}")
            continue
        files = os.listdir(path)
        count = len(files)
        print(f"Found {count} images in {label_name}")
        total_images += count
        
        label = 0 if label_name == 'benign' else 1
        for f in files:
            file_map.append((label, os.path.join(path, f)))
            
    if total_images == 0:
        return None, None
        
    print(f"Total images: {total_images}. Pre-allocating memory...")
    
    # 2. Pre-allocate arrays
    # Use uint8 for raw pixel values (0-255) to save memory (1 byte per pixel vs 4 bytes for float32)
    # XGBoost can handle numerical data fine.
    X = np.zeros((total_images, FLAT_DIM), dtype=np.uint8)
    y = np.zeros(total_images, dtype=np.uint8)
    
    # 3. Load Data
    print("Reading images...")
    for idx, (label, filepath) in enumerate(file_map):
        try:
            with Image.open(filepath) as img:
                # Ensure it's the right size and grayscale
                if img.size != (IMG_SIZE, IMG_SIZE):
                    img = img.resize((IMG_SIZE, IMG_SIZE))
                if img.mode != 'L':
                    img = img.convert('L')
                
                # Flatten and store
                X[idx] = np.array(img).flatten()
                y[idx] = label
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
        
        if (idx + 1) % 10000 == 0:
            print(f"Loaded {idx + 1} images...")
            
    end_time = time.time()
    print(f"Data loaded in {end_time - start_time:.2f} seconds.")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"Memory usage (X): {X.nbytes / 1024**2:.2f} MB")
    
    return X, y

def train_xgboost():
    # 1. Load Data
    X, y = load_data()
    
    if X is None:
        print("No data loaded!")
        return

    # 2. Split
    print("Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Model
    model = XGBClassifier(
        use_label_encoder=False, 
        eval_metric='logloss',
        tree_method='hist', # Efficient for large datasets
        random_state=42
    )

    # 4. Train
    print("Starting XGBoost training...")
    start_time = time.time()
    model.fit(X_train, y_train)
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")

    # 5. Evaluate
    print("\n--- Evaluation on Test Set ---")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    train_xgboost()
