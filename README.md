# 🎬 Movie Review Sentiment Prediction using Simple RNN

An end-to-end deep learning project that predicts whether a movie review is **Positive** or **Negative** using a **Simple Recurrent Neural Network (RNN)** trained on the **IMDB dataset**, deployed as an interactive web app with **Streamlit**.

---

## 📌 Project Overview

| | Details |
|---|---|
| **Task** | Binary Sentiment Classification (Positive / Negative) |
| **Model** | Simple RNN |
| **Dataset** | IMDB Movie Reviews (50,000 reviews) |
| **Feature Representation** | Word2Vec / Keras Embedding Layer |
| **Deployment** | Streamlit Web App |
| **Environment** | Google Colab (Training) + Local (Deployment) |

---

## 🏗️ Architecture

```
                    ┌──────────────┐
                    │  Input Text  │
                    │ (Movie Review)│
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  Tokenization │
                    │  & Encoding   │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │   Padding     │
                    │ (maxlen=500)  │
                    └──────┬───────┘
                           │
              ┌────────────▼────────────┐
              │   Embedding Layer       │
              │ (vocab=10000, dim=128)  │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │     SimpleRNN Layer     │
              │   (128 units, ReLU)     │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │      Dense Layer        │
              │  (1 unit, Sigmoid)      │
              └────────────┬────────────┘
                           │
                    ┌──────▼───────┐
                    │   Output     │
                    │ Positive >0.5│
                    │ Negative ≤0.5│
                    └──────────────┘
```

---

## 📁 Project Structure

```
SimpleRNN_Project/
├── SimpleRNN.ipynb      # Model training notebook (IMDB dataset)
├── embedding.ipynb      # Word embedding layer exploration
├── prediction.ipynb     # Model evaluation & inference
├── main.py              # Streamlit web app for deployment
└── simple_rnn_imdb.h5   # Trained model weights (~15MB)
```

---

## 📓 Notebooks

### 1. `embedding.ipynb` — Word Embeddings
- Explores Keras `Embedding` layer for converting word indices into dense vectors
- Demonstrates one-hot encoding, sequence padding, and embedding output shapes
- Builds a sample model: `Embedding(10000, 10)` → outputs 10-dim vectors per word

### 2. `SimpleRNN.ipynb` — Model Training
- Loads the **IMDB dataset** (25K train / 25K test) with a vocabulary of 10,000 words
- Pads all sequences to **500 tokens**
- Trains a **SimpleRNN** model:
  - `Embedding(10000, 128)` → `SimpleRNN(128)` → `Dense(1, sigmoid)`
  - **Total params**: ~1.31M
  - **Loss**: Binary Crossentropy
  - **Optimizer**: Adam
- Saves trained model as `simple_rnn_imdb.h5`

### 3. `prediction.ipynb` — Inference & Testing
- Loads the trained `.h5` model
- Preprocesses raw text input (tokenize → encode → pad)
- Predicts sentiment with confidence score
- Example: *"This movie was fantastic!"* → **Positive (Score: 0.978)**

---

## 🖥️ Streamlit Web App (`main.py`)

The trained model is deployed as an interactive web application:

- User enters a movie review in a text box
- Text is preprocessed (lowercased → tokenized → encoded using IMDB word index → padded to 500 tokens)
- SimpleRNN model predicts sentiment
- Displays **Positive/Negative** label with prediction confidence score

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Mananfrfr/Movie_Review_Prediction_RNN.git
cd Movie_Review_Prediction_RNN
```

### 2. Install Dependencies
```bash
pip install numpy tensorflow streamlit
```

### 3. Run the Web App
```bash
cd SimpleRNN_Project
streamlit run main.py
```

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| **Language** | Python 3.x |
| **Deep Learning** | TensorFlow / Keras |
| **Data** | NumPy |
| **Deployment** | Streamlit |
| **Training Environment** | Google Colab (Free GPU) |

---

## 📊 Results

- **Model**: SimpleRNN with Keras Embedding
- **Dataset**: 50,000 IMDB reviews (binary classification)
- **Sequence Length**: 500 tokens (pre-padded)
- **Embedding Dimension**: 128
- **RNN Units**: 128
- **Trainable Parameters**: 1,313,025

---

## 🔗 Pipeline

```
IMDB Dataset → Preprocessing → Embedding → SimpleRNN Training → .h5 Model → Streamlit Web App → Deployment
```

---

<p align="center">
  <b>Built with ❤️ using TensorFlow & Streamlit</b>
</p>
