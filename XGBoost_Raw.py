import pickle
import numpy as np
from sklearn.model_selection import train_test_split
# from sklearn.decomposition import PCA  # <--- Removed PCA
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import time

# 1. Load Data
print("Loading data...")
with open('qr_codes_29.pkl', 'rb') as f:
    X_raw = pickle.load(f)
with open('qr_codes_29_labels.pkl', 'rb') as f:
    y = pickle.load(f)

# 2. Flatten
samples = X_raw.shape[0]
X_flattened = X_raw.reshape(samples, -1) # 9987 x 4761

# 3. No PCA - Using Raw Features
print(f"Original Features: {X_flattened.shape[1]}")
print("Skipping PCA (using raw features)...")

# 4. Split & Train (Using X_flattened)
X_train, X_test, y_train, y_test = train_test_split(
    X_flattened, y, test_size=0.2, random_state=42
)

model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')

print("Starting training on raw features...")
start_time = time.time()
model.fit(X_train, y_train)
end_time = time.time()
print(f"Training completed in {end_time - start_time:.2f} seconds.")

# 5. Result

y_train_pred = model.predict(X_train)
train_acc = accuracy_score(y_train, y_train_pred)

y_test_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"Training Accuracy: {train_acc * 100:.2f}%")
print(f"Test Accuracy:     {test_acc * 100:.2f}%")


print("\nConfusion Matrix (Test Set):")
print(confusion_matrix(y_test, y_test_pred))

print("\nClassification Report (Test Set):")
print(classification_report(y_test, y_test_pred))
