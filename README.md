# Shakespearean LSTM Text Generator

An interview-ready, modular character-level LSTM (Long Short-Term Memory) text generator built from scratch using **TensorFlow/Keras**. This project downloads public Shakespeare scripts, preprocesses the raw text, builds vocabulary index structures, and trains a recurrent neural network to generate Shakespeare-style literary text from a seed phrase input.

---

## 🏗️ Project Architecture & Workflow

The pipeline is split into modular components following software engineering best practices:

```text
LSTM_Text_Generator/
├── requirements.txt         # Project dependencies
├── data_preprocessing.py    # Downloads, cleans, tokenizes, and pads data
├── model.py                 # Defines the Keras Sequential LSTM model structure
├── train.py                 # Splits dataset and coordinates model training with callbacks
├── generate.py              # Generates text based on prompt seeds and temperature
└── README.md                # Comprehensive documentation
```

### Data & Learning Pipeline Flow
```
[Raw Shakespeare Text] ➔ [data_preprocessing.py] ➔ Clean & Tokenize (29 classes)
                                   ↓
                           [Sliding Window] ➔ Input (Shape: N x 50) | Output (Shape: N x 29)
                                   ↓
                              [train.py] ➔ Shuffles ➔ Splits (80/20) ➔ Fit model
                                   ↓
             [Callbacks: EarlyStopping & Checkpoint] ➔ Saves 'best_lstm_model.h5'
                                   ↓
                            [generate.py] ➔ User Seed Input ➔ Predict & Decenter with Temp
```

---

## ⚡ Setup & Installation (Windows)

Follow these terminal commands in your Windows PowerShell or Command Prompt to initialize and install the project:

### 1. Initialize Virtual Environment
Create a virtual environment to manage dependencies isolated from your system Python.
If you have multiple Python versions (such as Python 3.14 which lacks TensorFlow support), use the Python Launcher to target Python 3.9:
```powershell
# Create venv using Python 3.9 (Anaconda version)
py -V:ContinuumAnalytics/Anaconda39-64 -m venv venv

# Activate venv (PowerShell)
.\venv\Scripts\Activate.ps1

# Activate venv (Command Prompt / CMD)
.\venv\Scripts\activate.bat
```

### 2. Configure OpenSSL DLLs (Required if using Anaconda Python on Windows)
If your base Python is Anaconda, you will see SSL connection errors when downloading the dataset or loading TensorFlow. Add the Anaconda DLL folder to your PATH environment variable before running scripts:
* **For PowerShell:**
  ```powershell
  $env:PATH = "C:\Users\HP\anaconda3\Library\bin;" + $env:PATH
  ```
* **For Command Prompt (CMD):**
  ```cmd
  set PATH=C:\Users\HP\anaconda3\Library\bin;%PATH%
  ```

### 3. Install Dependencies
Ensure `pip` is upgraded and install all required libraries:
```powershell
# Upgrade pip inside active environment
python -m pip install --upgrade pip

# Install requirements
pip install -r requirements.txt
```

---

## 🚀 How to Run the Project (Sequential Commands)

Run these commands in order within your activated virtual environment shell session:

### Step 1: Preprocess Data
Download the Tiny Shakespeare dataset, clean the punctuation, map characters, and save vocabulary files:
```powershell
python data_preprocessing.py
```
* **Output files created:** `shakespeare.txt` (raw data), `vocab_config.json` (character mappings).

### Step 2: Train the LSTM Model
Train the recurrent neural network on the preprocessed dataset:
```powershell
python train.py
```
* **Early Stopping:** Configured with `patience=2`. The training will halt if validation loss does not improve for 2 consecutive epochs.
* **Outputs created:** `best_lstm_model.h5` (lowest validation loss checkpoint), `final_lstm_model.h5` (final epoch weights).

### Step 3: Generate Shakespeare-like Text
Generate text character-by-character from a starting seed input:
```powershell
python generate.py
```
* To customize the starting seed prompt, generation size, or creativity level, open `generate.py` and modify the parameters at the bottom of the file.

---

## 🧠 Model Architecture Details

The model constructed in `model.py` compiles with the following optimized layers:

| Layer (Type) | Input Shape | Output Shape | Parameters | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Embedding** | `(None, 30)` | `(None, 30, 64)` | `1,792` | Projects character IDs into a continuous 64-dimensional vector space. |
| **LSTM** (128 units) | `(None, 30, 64)` | `(None, 128)` | `98,816` | Captures sequence history and learning context across the 30 character window. |
| **Dropout** (0.2) | `(None, 128)` | `(None, 128)` | `0` | regularizes training by ignoring 20% of inputs randomly, preventing overfitting. |
| **Dense** (Softmax) | `(None, 128)` | `(None, 28)` | `3,612` | Computes a probability distribution over the 28 unique characters. |

* **Loss Function**: `categorical_crossentropy`
* **Optimizer**: `Adam` (Learning Rate: `0.001`)

---

## 🔬 Core Concepts for Freshers (Interview Prep)

Be prepared to explain these concepts during your interview:

1. **Character-level vs. Word-level Modeling**:
   * *Character-level* (used here) has a tiny vocabulary size (29 vs. 10,000+ words). It is computationally lighter, doesn't suffer from "Out of Vocabulary" words, and can learn spelling/punctuation rules from scratch.
   * *Word-level* models require massive datasets and memory footprints but learn grammatical structure faster.

2. **Why do we need Padding?**
   * Neural networks require static tensor input dimensions (e.g. `(batch_size, seq_length)`). Keras `pad_sequences` prepends filler tokens (indices representing padding) if a user passes a short seed (e.g., "hello" has length 5, but the model expects length 50).

3. **What is Temperature Sampling?**
   * Raw prediction yields probability distributions.
   * **`temperature = 0`**: Greedy decoding (always choose the absolute highest probability). Yields repetitive, loop-prone text.
   * **`0.5 <= temperature <= 0.7`**: High quality, readable text with sound spelling structure.
   * **`temperature >= 1.0`**: Random, highly chaotic text with high creativity but many typos.

---

## 🛠️ Troubleshooting & Common Windows Errors

### 1. `ImportError: DLL load failed while importing _pywrap_tensorflow_internal`
* **Cause**: This happens if the CPU lacks AVX/AVX2 instruction sets required by newer TensorFlow wheels, or if Visual C++ Redistributable is missing.
* **Solution**:
  1. Install the latest [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).
  2. If your CPU is older, downgrade TensorFlow to `2.10.0` or run a CPU-optimized version by pinning `tensorflow==2.10.0` in your `requirements.txt` (which has been completed in this project).

### 2. `SSLError: Can't connect to HTTPS URL because the SSL module is not available`
* **Cause**: Anaconda Python installation does not expose OpenSSL DLL files to the system PATH.
* **Solution**: Expose Anaconda Library to path before running scripts:
  ```powershell
  $env:PATH = "C:\Users\HP\anaconda3\Library\bin;" + $env:PATH
  ```

### 3. `ResourceExhaustedError: OOM (Out Of Memory)`
* **Cause**: Batch size or model size is too large for the computer's CPU/GPU memory.
* **Solution**: Open `train.py` and reduce `BATCH_SIZE = 128` to `BATCH_SIZE = 64` or `BATCH_SIZE = 32`.
