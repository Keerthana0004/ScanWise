import pickle
import matplotlib.pyplot as plt
import numpy as np
import random

# Load data
with open('qr_codes_29.pkl', 'rb') as f:
    X = pickle.load(f)
with open('qr_codes_29_labels.pkl', 'rb') as f:
    y = pickle.load(f)

# Find indices
idx_0 = np.where(y == 0)[0]
idx_1 = np.where(y == 1)[0]

# Plot
fig, axes = plt.subplots(2, 5, figsize=(15, 6))

# Class 0 (Benign)
for i in range(5):
    idx = random.choice(idx_0)
    axes[0, i].imshow(X[idx], cmap='gray')
    axes[0, i].set_title(f"Benign ({idx})")
    axes[0, i].axis('off')

# Class 1 (Malicious)
for i in range(5):
    idx = random.choice(idx_1)
    axes[1, i].imshow(X[idx], cmap='gray')
    axes[1, i].set_title(f"Malicious ({idx})")
    axes[1, i].axis('off')

plt.tight_layout()
plt.savefig('qr_samples.png')
print("Samples saved to qr_samples.png")
