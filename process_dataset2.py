import os
import numpy as np
from PIL import Image
import time
from multiprocessing import Pool, cpu_count, Lock

# Configuration
DATASET_PATH = 'dataset2/QR codes'
CATEGORIES = {
    'benign': 'benign/benign', 
    'malicious': 'malicious/malicious'
}
OUTPUT_BASE = 'dataset2_processed'
IMG_SIZE_CNN = 100
IMG_SIZE_XGB = 69
ERROR_LOG = 'processing_errors.log'

def ensure_dir_structure():
    for res in [IMG_SIZE_CNN, IMG_SIZE_XGB]:
        for cat in CATEGORIES.keys():
            os.makedirs(os.path.join(OUTPUT_BASE, f"{res}x{res}", cat), exist_ok=True)

def process_single_image(args):
    """
    args: (file_path, label_name, filename)
    """
    file_path, label_name, filename = args
    
    # Check if output exists (Resume capability)
    target_xgb = os.path.join(OUTPUT_BASE, f"{IMG_SIZE_XGB}x{IMG_SIZE_XGB}", label_name, filename)
    if os.path.exists(target_xgb):
        return True # Already processed

    try:
        with Image.open(file_path) as img:
            img = img.convert('L')
            
            # Save 100x100
            img_cnn = img.resize((IMG_SIZE_CNN, IMG_SIZE_CNN))
            save_path_cnn = os.path.join(OUTPUT_BASE, f"{IMG_SIZE_CNN}x{IMG_SIZE_CNN}", label_name, filename)
            img_cnn.save(save_path_cnn)
            
            # Save 69x69
            img_xgb = img.resize((IMG_SIZE_XGB, IMG_SIZE_XGB))
            img_xgb.save(target_xgb)
            return True
            
    except Exception as e:
        with open(ERROR_LOG, "a") as f:
            f.write(f"{filename}: {e}\n")
        return False

def process_data():
    start_time = time.time()
    ensure_dir_structure()
    
    # Clear error log
    if os.path.exists(ERROR_LOG):
        os.remove(ERROR_LOG)
    
    print(f"Starting parallel processing with {cpu_count()} cores.")
    
    tasks = []
    
    # Collect all tasks first
    for label_name, subpath in CATEGORIES.items():
        dir_path = os.path.join(DATASET_PATH, subpath)
        if not os.path.exists(dir_path):
            print(f"Error: Directory {dir_path} not found!")
            continue
            
        files = os.listdir(dir_path)
        print(f"Found {len(files)} files in {label_name}.")
        
        for file in files:
            tasks.append((os.path.join(dir_path, file), label_name, file))
            
    print(f"Total images to process: {len(tasks)}")
    
    # Run in parallel
    with Pool(processes=cpu_count()) as pool:
        results = pool.map(process_single_image, tasks, chunksize=100)
    
    success_count = sum(results)
    end_time = time.time()
    
    print(f"Completed! Successfully processed {success_count}/{len(tasks)} images in {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    process_data()
