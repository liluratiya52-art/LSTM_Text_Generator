"""
generate.py

This module contains the text generation pipeline:
1. Loads the trained LSTM model.
2. Loads the character mappings (vocab_config.json) generated during preprocessing.
3. Preprocesses the user's seed text.
4. Generates a specified number of characters using temperature-based sampling.
5. Can be run directly from the command line with user-defined seeds and temperatures.
"""

import os
import json
import string
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Constants
VOCAB_FILENAME = "vocab_config.json"
MODEL_FILENAME = "best_lstm_model.h5"
SEQ_LENGTH = 30  # Must match the training sequence length


def load_vocab_mappings(path=VOCAB_FILENAME):
    """
    Loads character-to-index and index-to-character dictionaries from the configuration JSON.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"[-] Vocabulary config not found at {path}. Please run data_preprocessing.py first.")
        
    with open(path, "r", encoding="utf-8") as f:
        vocab_config = json.load(f)
        
    char_to_idx = vocab_config["char_to_idx"]
    # Convert keys of idx_to_char back to integers (JSON keys are stored as strings)
    idx_to_char = {int(k): v for k, v in vocab_config["idx_to_char"].items()}
    
    return char_to_idx, idx_to_char


def preprocess_seed(seed_text):
    """
    Cleans user input to match the training data preprocessing.
    """
    # 1. Convert to lowercase
    seed_text = seed_text.lower()
    
    # 2. Remove punctuation
    translator = str.maketrans("", "", string.punctuation)
    clean_seed = seed_text.translate(translator)
    
    return clean_seed


def sample_with_temperature(preds, temperature=0.5):
    """
    Helper function to sample an index from a probability array.
    
    - Lower temperature: more conservative, repetitive, and grammatically correct predictions.
    - Higher temperature: more creative, diverse, but prone to spelling errors and nonsense.
    """
    # If temperature is close to 0, return the index with the highest probability (greedy search)
    if temperature <= 1e-3:
        return np.argmax(preds)
        
    preds = np.asarray(preds).astype("float64")
    
    # Apply temperature scaling: log-probabilities scaled by the temperature
    # We add a tiny epsilon (1e-7) to avoid dividing/log-calculating zero
    preds = np.log(preds + 1e-7) / temperature
    
    # Compute exponential of scaled values
    exp_preds = np.exp(preds)
    
    # Re-normalize to form a valid probability distribution (summing to 1)
    preds = exp_preds / np.sum(exp_preds)
    
    # Draw a single multinomial sample from the distribution
    probas = np.random.multinomial(1, preds, 1)
    
    # Return the index of the drawn sample
    return np.argmax(probas)


def generate_text(model, char_to_idx, idx_to_char, seed, num_chars_to_generate=400, temperature=0.5):
    """
    Generates new text starting from a seed string.
    """
    print(f"[*] Seed text input: '{seed}'")
    print(f"[*] Generating {num_chars_to_generate} characters at temperature {temperature}...")
    
    # 1. Clean the seed input
    clean_seed = preprocess_seed(seed)
    generated = clean_seed
    
    # 2. Sequential character generation loop
    for _ in range(num_chars_to_generate):
        # Convert characters in the current seed window to their integer indices
        # We only look at characters that are recognized in our vocabulary
        sequence = [char_to_idx[char] for char in generated if char in char_to_idx]
        
        # Pad or truncate the sequence to match the model's expected input shape (1, SEQ_LENGTH)
        # padding='pre' pads with 0s at the start if the seed is shorter than SEQ_LENGTH
        # truncating='pre' drops oldest characters if the sequence exceeds SEQ_LENGTH
        padded_sequence = pad_sequences([sequence], maxlen=SEQ_LENGTH, padding="pre", truncating="pre")
        
        # Predict the next character probability distribution (shape: (1, vocab_size))
        preds = model.predict(padded_sequence, verbose=0)[0]
        
        # Sample the next character's index using temperature-scaled probabilities
        next_idx = sample_with_temperature(preds, temperature)
        
        # Map index back to character
        next_char = idx_to_char[next_idx]
        
        # Append generated character to the running text
        generated += next_char
        
    return generated


if __name__ == "__main__":
    # Check if a trained model exists
    model_path = MODEL_FILENAME
    # If the checkpoint isn't found, try the final model
    if not os.path.exists(model_path):
        model_path = "final_lstm_model.h5"
        
    if not os.path.exists(model_path):
        print(f"[-] Error: Could not find '{MODEL_FILENAME}' or 'final_lstm_model.h5'.")
        print("    Please run train.py first to train and save the model.")
    else:
        # Load the vocabulary mappings
        char_to_idx, idx_to_char = load_vocab_mappings()
        
        # Load the compiled Keras model
        print(f"[*] Loading model from {model_path}...")
        model = tf.keras.models.load_model(model_path)
        print("[+] Model loaded successfully.")
        
        # Define seed text and generation settings
        user_seed = "To be or not to be that is the question"
        user_temp = 0.6
        
        # Generate text
        result = generate_text(
            model=model,
            char_to_idx=char_to_idx,
            idx_to_char=idx_to_char,
            seed=user_seed,
            num_chars_to_generate=300,
            temperature=user_temp
        )
        
        print("\n=== Generated Shakespeare Text ===")
        print(result)
        print("==================================")
