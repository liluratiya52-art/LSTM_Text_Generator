"""
data_preprocessing.py

This module handles the data pipeline for the LSTM Text Generator:
1. Downloads the public Shakespeare dataset.
2. Preprocesses the text (lowercasing, removing punctuation).
3. Tokenizes the text at the character level.
4. Generates input-output sequence pairs using a sliding window.
5. Pads/truncates sequences to a fixed length using Keras preprocessing.
6. Saves the preprocessed data and vocabulary mappings for training.
"""

import os
import string
import json
import requests
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

# URL to download the public Tiny Shakespeare dataset (provided by Andrej Karpathy)
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_FILENAME = "shakespeare.txt"
VOCAB_FILENAME = "vocab_config.json"


def download_dataset(url=DATA_URL, filename=DATA_FILENAME):
    """
    Downloads the dataset from the specified URL if it does not already exist locally.
    """
    if not os.path.exists(filename):
        print(f"[*] Downloading Shakespeare dataset from {url}...")
        response = requests.get(url)
        # Check if the download was successful (HTTP status code 200)
        response.raise_for_status()
        with open(filename, "w", encoding="utf-8") as f:
            f.write(response.text)
        print(f"[+] Dataset saved to {filename}")
    else:
        print(f"[+] Dataset already exists locally as {filename}")
    
    # Read and return the raw text
    with open(filename, "r", encoding="utf-8") as f:
        return f.read()


def preprocess_text(text):
    """
    Cleans the raw text:
    1. Converts everything to lowercase.
    2. Removes punctuation while preserving whitespace and newlines.
    """
    print("[*] Preprocessing text (lowercasing and removing punctuation)...")
    # Convert all characters to lowercase
    text = text.lower()
    
    # Create a translation table that maps punctuation characters to None (deleting them)
    # string.punctuation contains: !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
    translator = str.maketrans("", "", string.punctuation)
    
    # Apply the translation to remove punctuation
    clean_text = text.translate(translator)
    
    print(f"[+] Preprocessing complete. Cleaned text sample: {repr(clean_text[:100])}")
    return clean_text


def build_vocab(text, save_path=VOCAB_FILENAME):
    """
    Creates character-to-index and index-to-character mapping dictionaries.
    Saves the mappings as a JSON file for the model and generation script to use.
    """
    print("[*] Tokenizing text & building vocabulary mappings...")
    # Find all unique characters in the cleaned text
    unique_chars = sorted(list(set(text)))
    
    # Create dictionary mapping: character -> integer index
    char_to_idx = {char: idx for idx, char in enumerate(unique_chars)}
    # Create dictionary mapping: integer index -> character
    idx_to_char = {idx: char for idx, char in enumerate(unique_chars)}
    
    print(f"[+] Vocabulary built with {len(unique_chars)} unique characters.")
    
    # Save mappings to a JSON file so they are preserved for training and generation
    vocab_config = {
        "char_to_idx": char_to_idx,
        # Convert keys in idx_to_char to string for JSON compliance
        "idx_to_char": {str(k): v for k, v in idx_to_char.items()}
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(vocab_config, f, indent=4)
    print(f"[+] Vocabulary configuration saved to {save_path}")
    
    return char_to_idx, idx_to_char


def create_sequences(text, char_to_idx, seq_length=100, step=3):
    """
    Splits the continuous text into overlapping input sequences of length 'seq_length'
    and targets (the single character that immediately follows the sequence).
    """
    print(f"[*] Extracting input/output sequences (length={seq_length}, step={step})...")
    input_sequences = []
    target_chars = []
    
    # Extract sequences using a sliding window
    # We stop when the window is close to the end of the text
    for i in range(0, len(text) - seq_length, step):
        # Input sequence is a substring of length 'seq_length'
        seq_in = text[i : i + seq_length]
        # Target character is the single character right after the input sequence
        char_out = text[i + seq_length]
        
        # Convert characters in the sequence to their corresponding integer indices
        input_sequences.append([char_to_idx[char] for char in seq_in])
        # Convert the target character to its integer index
        target_chars.append(char_to_idx[char_out])
        
    print(f"[+] Extracted {len(input_sequences)} sequences.")
    return input_sequences, target_chars


def pad_and_prepare_data(input_sequences, target_chars, vocab_size, seq_length=100):
    """
    Pads sequences to ensure uniform length using Keras pad_sequences.
    One-hot encodes the targets to align with categorical_crossentropy loss.
    """
    print("[*] Padding sequences and one-hot encoding target characters...")
    
    # Keras pad_sequences pads sequences with 0s at the beginning (pre-padding) or end (post-padding)
    # Here, we pad at the beginning (pre) up to seq_length.
    # Note: Our sliding window sequences are already seq_length, but pad_sequences is crucial
    # for handling variable-length user seed inputs during generation.
    padded_inputs = pad_sequences(input_sequences, maxlen=seq_length, padding="pre", truncating="pre")
    
    # Convert targets to one-hot encoded format (e.g. index 3 -> [0, 0, 0, 1, 0, ...])
    # to fit with standard categorical_crossentropy loss in classification tasks
    one_hot_targets = to_categorical(target_chars, num_classes=vocab_size)
    
    print(f"[+] Shape of inputs: {padded_inputs.shape}")
    print(f"[+] Shape of targets: {one_hot_targets.shape}")
    return padded_inputs, one_hot_targets


def run_preprocessing_pipeline(seq_length=100, step=3):
    """
    Runs the complete preprocessing pipeline from raw download to ready-to-train matrices.
    """
    # Step 1: Download/Load the raw dataset (limited to first 150,000 characters for demo)
    raw_text = download_dataset()[:150000]
    
    # Step 2: Clean the text
    cleaned_text = preprocess_text(raw_text)
    
    # Step 3: Create character mappings (Tokenization)
    char_to_idx, idx_to_char = build_vocab(cleaned_text)
    vocab_size = len(char_to_idx)
    
    # Step 4: Extract sliding sequences
    raw_sequences, raw_targets = create_sequences(cleaned_text, char_to_idx, seq_length, step)
    
    # Step 5: Pad sequences and one-hot encode target labels
    x_data, y_data = pad_and_prepare_data(raw_sequences, raw_targets, vocab_size, seq_length)
    
    return x_data, y_data, char_to_idx, idx_to_char, vocab_size


# This block allows running this file directly to test the data pipeline
if __name__ == "__main__":
    print("=== Testing Data Preprocessing Pipeline ===")
    x, y, char_to_idx, idx_to_char, vocab_size = run_preprocessing_pipeline(seq_length=50, step=10)
    print("Preproccessing Pipeline completed successfully!")
    print(f"Vocabulary Size: {vocab_size}")
    print(f"X shape: {x.shape}, Y shape: {y.shape}")
