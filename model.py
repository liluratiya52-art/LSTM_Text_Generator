"""
model.py

This module contains the network architecture of the LSTM Text Generator.
The model consists of:
1. An Embedding layer (to map integer token indices to dense vectors).
2. An LSTM layer (to capture sequential/temporal patterns in the text).
3. A Dropout layer (to prevent overfitting).
4. A Dense output layer with Softmax activation (to predict a probability distribution over the character vocabulary).
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam


def build_lstm_model(vocab_size, seq_length, embedding_dim=64, lstm_units=128, learning_rate=0.001):
    """
    Builds and compiles a character-level LSTM model using the Sequential API.
    
    Parameters:
        vocab_size (int): The number of unique characters in the dataset.
        seq_length (int): The length of the input sequences (lookback window).
        embedding_dim (int): The dimensionality of the embedding vectors.
        lstm_units (int): The number of hidden units in the LSTM layer.
        learning_rate (float): The learning rate for the Adam optimizer.
        
    Returns:
        model (Sequential): Compiled Keras Sequential Model.
    """
    print(f"[*] Building LSTM Model architecture...")
    print(f"    - Vocab Size: {vocab_size}")
    print(f"    - Sequence Length: {seq_length}")
    print(f"    - Embedding Dimension: {embedding_dim}")
    print(f"    - LSTM Units: {lstm_units}")
    
    # Initialize a Sequential model (layers are stacked linearly)
    model = Sequential()
    
    # 1. Embedding Layer
    # Converts input character integer indices into dense vectors of fixed size (embedding_dim).
    # input_dim: Size of the vocabulary (total unique characters).
    # output_dim: Size of the dense embedding vector.
    # input_length: Length of input sequences.
    model.add(Embedding(
        input_dim=vocab_size, 
        output_dim=embedding_dim, 
        input_length=seq_length,
        name="character_embedding"
    ))
    
    # 2. LSTM (Long Short-Term Memory) Layer
    # Standard recurrent layer to learn long-range patterns in sequences.
    # We set return_sequences=False because we only need the output at the last time step to predict the next character.
    model.add(LSTM(
        units=lstm_units, 
        return_sequences=False,
        name="lstm_layer"
    ))
    
    # 3. Dropout Layer
    # Regularization technique that randomly sets input units to 0 with a frequency of 0.2
    # during training time, which helps prevent neural network overfitting.
    model.add(Dropout(0.2, name="dropout_layer"))
    
    # 4. Dense (Output) Layer
    # Fully connected layer that outputs a vector of size vocab_size.
    # The activation='softmax' function converts the output logits into a probability distribution
    # representing the likelihood of each character in the vocabulary being the next one.
    model.add(Dense(
        units=vocab_size, 
        activation="softmax",
        name="dense_output"
    ))
    
    print("[*] Compiling model with Adam optimizer and categorical_crossentropy loss...")
    # Compile the model with:
    # - Optimizer: Adam (an adaptive learning rate optimization algorithm).
    # - Loss function: categorical_crossentropy (since we are classifying characters and targets are one-hot encoded).
    # - Metrics: Accuracy (to track training and validation performance).
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    print("[+] Model built and compiled successfully.")
    return model


# This block allows running this file directly to output the model summary
if __name__ == "__main__":
    print("=== Testing Model Construction ===")
    test_model = build_lstm_model(vocab_size=29, seq_length=30)
    # Print the network structure to the console
    test_model.summary()
