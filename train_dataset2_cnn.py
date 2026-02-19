import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Rescaling
from tensorflow.keras.optimizers import Adam
import os
import time

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Configuration
DATA_DIR = 'dataset2_processed/100x100'
IMG_SIZE = 100
BATCH_SIZE = 64

def train_cnn():
    if not os.path.exists(DATA_DIR):
        print(f"Data directory {DATA_DIR} not found. Run process_dataset2.py first.")
        return

    print("Loading data using image_dataset_from_directory...")
    
    # 1. Load Datasets
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='grayscale'
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode='grayscale'
    )

    # 2. Configure for Performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    # 3. Build Model
    model = Sequential([
        Rescaling(1./255, input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        
        # Block 1
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Block 2
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Block 3
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Classifier
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    model.summary()
    
    # 4. Train
    print("\nStarting CNN training...")
    start_time = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        verbose=1
    )
    end_time = time.time()
    print(f"Training took {end_time - start_time:.2f} seconds.")
    
    # 5. Evaluate (on validation set for now, or split test separately if needed)
    print("\n--- Evaluation on Validation Set ---")
    loss, acc = model.evaluate(val_ds, verbose=0)
    print(f"Validation Accuracy: {acc * 100:.2f}%")
    
    # Save Model
    model.save('cnn_model_dataset2.h5')
    print("Model saved as 'cnn_model_dataset2.h5'")

if __name__ == "__main__":
    train_cnn()
