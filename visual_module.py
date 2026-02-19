import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import time
import os

MODEL_FILE = 'visual_qr_model.json'

def train_and_save_model(data_path='qr_codes_29.pkl', labels_path='qr_codes_29_labels.pkl'):
    """
    Trains the XGBoost model on raw QR code pixels and saves it.
    """
    print("Loading data...")
    with open(data_path, 'rb') as f:
        X_raw = pickle.load(f)
    with open(labels_path, 'rb') as f:
        y = pickle.load(f)

    # Flatten: (N, 69, 69) -> (N, 4761)
    samples = X_raw.shape[0]
    X_flattened = X_raw.reshape(samples, -1)
    
    print(f"Dataset shape: {X_flattened.shape}")
    print("Using raw features (no PCA)...")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_flattened, y, test_size=0.2, random_state=42
    )

    # Train
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    print("Starting training...")
    start_time = time.time()
    model.fit(X_train, y_train)
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc * 100:.2f}%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save
    model.save_model(MODEL_FILE)
    print(f"Model saved to {MODEL_FILE}")
    
    return model, acc

class VisualQRScanner:
    """
    Class to be used by the Hybrid System.
    """
    def __init__(self, model_path=MODEL_FILE):
        self.model = XGBClassifier()
        if os.path.exists(model_path):
            self.model.load_model(model_path)
            print(f"Loaded visual model from {model_path}")
        else:
            print(f"Model file {model_path} not found. Please train first.")
            self.model = None

    def predict_score(self, image_array):
        """
        Input: numpy array of shape (69, 69) or (4761,)
        Output: Probability of being Malicious (0.0 to 1.0)
        """
        if self.model is None:
            raise Exception("Model not loaded.")
            
        # Ensure input is flattened (1, 4761)
        if image_array.ndim > 1:
            features = image_array.flatten().reshape(1, -1)
        else:
            features = image_array.reshape(1, -1)
            
        # Get probability of class 1 (Malicious)
        prob = self.model.predict_proba(features)[0][1]
        return prob

if __name__ == "__main__":
    # If run as a script, train the model
    train_and_save_model()
