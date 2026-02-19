import os
from PIL import Image
import numpy as np

dataset_path = 'dataset2/QR codes'
categories = ['benign/benign', 'malicious/malicious']

print(f"Analyzing dataset at {dataset_path}...")

total_files = 0
stats = {}

for category in categories:
    dir_path = os.path.join(dataset_path, category)
    if not os.path.exists(dir_path):
        print(f"Warning: Directory {dir_path} does not exist.")
        continue
    
    files = os.listdir(dir_path)
    count = len(files)
    stats[category] = count
    total_files += count
    print(f"Category '{category}': {count} images")

    # Check first few images for dimensions
    print(f"Checking dimensions for '{category}'...")
    distinct_shapes = set()
    for i, file in enumerate(files[:100]): # Check first 100
        try:
            img_path = os.path.join(dir_path, file)
            with Image.open(img_path) as img:
                distinct_shapes.add(img.size)
                if i == 0:
                    print(f"Sample image mode: {img.mode}")
        except Exception as e:
            print(f"Error reading {file}: {e}")
    
    print(f"Distinct shapes (W, H) in first 100 images of '{category}': {distinct_shapes}")

print("\nSummary:")
print(stats)
print(f"Total images: {total_files}")
