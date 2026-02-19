import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA  # <--- New Tool
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load Data
print("Loading data...")
with open('qr_codes_29.pkl', 'rb') as f:
    X_raw = pickle.load(f)
with open('qr_codes_29_labels.pkl', 'rb') as f:
    y = pickle.load(f)

# 2. Flatten (Still needed initially)
samples = X_raw.shape[0]
X_flattened = X_raw.reshape(samples, -1) # 9987 x 4761

# 3. Apply PCA (The Optimization)
print(f"Original Features: {X_flattened.shape[1]}")
print("Applying PCA to compress data...")

# Keep 95% of the important information, discard the rest
pca = PCA(n_components=0.95) 
X_pca = pca.fit_transform(X_flattened)

print(f"Compressed Features: {X_pca.shape[1]}") 
# Likely drops from 4761 -> ~200-300 features

# 4. Split & Train (Same as before, but using X_pca)
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)

model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

# 5. Result
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy with PCA: {acc * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
