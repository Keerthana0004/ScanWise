import pickle
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import time

# 1. Load Data
print("Loading data...")
with open('qr_codes_29.pkl', 'rb') as f:
    X_raw = pickle.load(f)
with open('qr_codes_29_labels.pkl', 'rb') as f:
    y = pickle.load(f)

# 2. Flatten & Setup
samples = X_raw.shape[0]
X_flattened = X_raw.reshape(samples, -1) 

X_train, X_test, y_train, y_test = train_test_split(
    X_flattened, y, test_size=0.2, random_state=42
)

# 3. Define Hyperparameter Grid
# Focused on regularization to reduce overfitting
param_dist = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'max_depth': [3, 4, 5, 6],           # Shallower trees
    'min_child_weight': [1, 5, 10],      # Higher values prevent specific case learning
    'gamma': [0.5, 1, 1.5, 2],           # Split requirement
    'subsample': [0.6, 0.8, 1.0],        # Fraction of samples
    'colsample_bytree': [0.6, 0.8, 1.0], # Fraction of features
    'reg_alpha': [0, 0.005, 0.01, 0.05], # L1 Regularization
    'reg_lambda': [1, 1.5, 2]            # L2 Regularization (default is 1)
}

xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

# 4. Randomized Search
print("Starting RandomizedSearchCV (this might take a minute)...")
random_search = RandomizedSearchCV(
    estimator=xgb,
    param_distributions=param_dist,
    n_iter=20, # Try 20 random combinations
    scoring='accuracy',
    n_jobs=-1, # Use all cores
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    verbose=1,
    random_state=42
)

start_time = time.time()
random_search.fit(X_train, y_train)
end_time = time.time()

print(f"Search completed in {end_time - start_time:.2f} seconds.")

# 5. Best Results
best_model = random_search.best_estimator_
print("\nBest Hyperparameters:")
for param, value in random_search.best_params_.items():
    print(f"  {param}: {value}")

# 6. Evaluation
print("\n--- Evaluation on Test Set ---")
y_train_pred = best_model.predict(X_train)
train_acc = accuracy_score(y_train, y_train_pred)

y_test_pred = best_model.predict(X_test)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"Training Accuracy: {train_acc * 100:.2f}%")
print(f"Test Accuracy:     {test_acc * 100:.2f}%")

if train_acc - test_acc < 0.05:
    print("SUCCESS: Overfitting significantly reduced.")
else:
    print("Evaluation: Overfitting might still exist, but check if test accuracy improved.")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))
