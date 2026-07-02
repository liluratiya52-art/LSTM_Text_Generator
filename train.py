"""
train.py

This module manages the training process for the LSTM Text Generator:
1. Imports preprocessing from data_preprocessing.py.
2. Imports the model architecture from model.py.
3. Shuffles and splits the sequence data into training and validation sets.
4. Initializes callbacks (EarlyStopping, ModelCheckpoint).
5. Fits the model on the training data and evaluates on validation data.
6. Saves the final model weights and files.
"""

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from data_preprocessing import run_preprocessing_pipeline
from model import build_lstm_model

# Constants for training configuration
SEQ_LENGTH = 30       # Number of preceding characters to look at (reduced from 50)
STEP = 10             # Step size for sliding window sequence extraction (increased from 3)
EMBEDDING_DIM = 64    # Size of the character embedding vector (reduced from 128)
LSTM_UNITS = 128      # Number of hidden memory cells in LSTM (reduced from 256)
BATCH_SIZE = 128      # Number of training samples processed before gradient update (increased from 32)
EPOCHS = 5            # Number of complete passes through the dataset (reduced from 20)
VAL_SPLIT = 0.2       # Proportion of data used for validation (20%)
MODEL_FILENAME = "best_lstm_model.h5"  # File path to save the best model


def prepare_train_val_split(x_data, y_data, split_ratio=VAL_SPLIT):
    """
    Shuffles the dataset and splits it into training and validation sets manually
    using NumPy. This ensures transparency and avoids external library dependencies.
    """
    print("[*] Shuffling and splitting dataset...")
    num_samples = x_data.shape[0]
    
    # 1. Generate shuffled indices to ensure random distribution of sequences
    indices = np.arange(num_samples)
    np.random.seed(42)  # Set seed for reproducibility
    np.random.shuffle(indices)
    
    # Apply shuffled indices to inputs and targets
    x_shuffled = x_data[indices]
    y_shuffled = y_data[indices]
    
    # 2. Determine split boundary index
    split_index = int(num_samples * (1.0 - split_ratio))
    
    # 3. Slice data into training and validation chunks
    x_train, x_val = x_shuffled[:split_index], x_shuffled[split_index:]
    y_train, y_val = y_shuffled[:split_index], y_shuffled[split_index:]
    
    print(f"[+] Split complete:")
    print(f"    - Training samples: {x_train.shape[0]}")
    print(f"    - Validation samples: {x_val.shape[0]}")
    
    return x_train, y_train, x_val, y_val


def run_training():
    """
    Executes the full training pipeline: Data Loading, Split, Compilation, Callbacks, and Fitting.
    """
    print("=== Phase 1: Data Preparation ===")
    # 1. Run preprocessing pipeline to retrieve sequences and tokenizer metadata
    x, y, char_to_idx, idx_to_char, vocab_size = run_preprocessing_pipeline(
        seq_length=SEQ_LENGTH, 
        step=STEP
    )
    
    # 2. Split dataset into train and validation sets
    x_train, y_train, x_val, y_val = prepare_train_val_split(x, y, VAL_SPLIT)
    
    print("\n=== Phase 2: Model Instantiation ===")
    # 3. Construct and compile model using our configuration parameters
    model = build_lstm_model(
        vocab_size=vocab_size,
        seq_length=SEQ_LENGTH,
        embedding_dim=EMBEDDING_DIM,
        lstm_units=LSTM_UNITS
    )
    
    print("\n=== Phase 3: Setup Callbacks ===")
    # 4. Setup EarlyStopping callback
    # - monitor='val_loss': Watch validation loss
    # - patience=2: If val_loss does not improve for 2 consecutive epochs, stop training (reduced from 3)
    # - restore_best_weights=True: Revert model parameters to the epoch with the lowest val_loss
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1
    )
    
    # 5. Setup ModelCheckpoint callback
    # - filepath: Where to save the model file
    # - monitor='val_loss': Save based on validation performance
    # - save_best_only=True: Only overwrite the file if the current epoch model has a lower validation loss
    model_checkpoint = ModelCheckpoint(
        filepath=MODEL_FILENAME,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
    
    callbacks_list = [early_stopping, model_checkpoint]
    print(f"[+] Callbacks initialized: EarlyStopping (patience=3) and ModelCheckpoint ('{MODEL_FILENAME}').")
    
    print("\n=== Phase 4: Model Training ===")
    # 6. Train the model
    # - validation_data: Pass explicit validation sets
    # - shuffle=True: Shuffles batches during training
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks_list,
        shuffle=True,
        verbose=1
    )
    
    print("\n=== Phase 5: Saving Final Model ===")
    # 7. Explicitly save the final trained model
    final_filename = "final_lstm_model.h5"
    model.save(final_filename)
    print(f"[+] Final trained model saved as {final_filename}")
    
    return history


if __name__ == "__main__":
    run_training()
