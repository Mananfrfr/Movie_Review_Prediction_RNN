# 🧠 Gen AI — End-to-End Deep Learning & NLP Projects

A comprehensive repository covering the full journey from **Python fundamentals** → **Natural Language Processing (NLP)** → **Deep Learning with RNNs** → **Streamlit Web App Deployment**. The capstone project is an **IMDB Movie Review Sentiment Classifier** built using a Simple RNN and deployed with Streamlit.

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Repository Structure](#-repository-structure)
- [Module 1: Python Basics](#-module-1-python-basics)
- [Module 2: NLP with NLTK](#-module-2-nlp-with-nltk)
- [Module 3: SimpleRNN — IMDB Sentiment Analysis](#-module-3-simplernn--imdb-sentiment-analysis)
- [Module 4: Streamlit Web Apps](#-module-4-streamlit-web-apps)
- [Tech Stack](#-tech-stack)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Project Architecture](#-project-architecture)
- [Results](#-results)
- [License](#-license)

---

## 🎯 Project Overview

This repository is a structured learning path through Generative AI fundamentals, progressing from basic Python to deploying a production-ready deep learning model:

| Phase | Focus Area | Key Outcome |
|-------|-----------|-------------|
| **Phase 1** | Python Basics & OOP | Foundation in Python programming |
| **Phase 2** | NLP Preprocessing | Text cleaning, tokenization, feature engineering |
| **Phase 3** | Deep Learning (RNN) | Sentiment analysis model trained on IMDB dataset |
| **Phase 4** | Deployment | Interactive Streamlit web application |

---

## 📁 Repository Structure

```
Gen AI/
│
├── 1-Python-Basics/             # Python fundamentals
│   ├── 1.py                     # Array input/output operations
│   ├── 1.ipynb                  # Python basics notebook
│   └── OOps.ipynb               # Object-Oriented Programming concepts
│
├── Nltk/                        # NLP preprocessing & feature engineering
│   ├── tokenization example.ipynb   # Word & sentence tokenization
│   ├── stemming_preprocessing.ipynb # Porter & Lancaster stemming
│   ├── lemitization.ipynb           # WordNet lemmatization
│   ├── stopwords.ipynb              # Stopword removal & text cleaning
│   ├── name_entity.ipynb            # Named Entity Recognition (NER)
│   ├── bow.ipynb                    # Bag of Words + spam classifier
│   ├── tfidf.ipynb                  # TF-IDF vectorization + spam classifier
│   ├── word2vec.ipynb               # Word2Vec embeddings (Gensim)
│   ├── spam.csv                     # SMS Spam Collection dataset
│   └── SMSSpamCollection            # Raw spam dataset
│
├── SimpleRNN_Project/           # End-to-end RNN sentiment analysis
│   ├── embedding.ipynb          # Word embedding layer exploration
│   ├── SimpleRNN.ipynb          # Model training (SimpleRNN on IMDB)
│   ├── prediction.ipynb         # Model evaluation & predictions
│   ├── main.py                  # Streamlit deployment app
│   └── simple_rnn_imdb.h5       # Trained model weights
│
├── Streamlit/                   # Streamlit learning & basics
│   ├── app.py                   # Basic Streamlit app (DataFrames & charts)
│   └── widgets.py               # Streamlit widgets (input, slider, selectbox)
│
├── requirements.txt             # Project dependencies
└── .gitignore                   # Git ignore rules
```

---

## 🐍 Module 1: Python Basics

Foundational Python programming covering core concepts:

- **`1.py` / `1.ipynb`** — Multi-dimensional array operations, user input handling, loops, and formatted output
- **`OOps.ipynb`** — Object-Oriented Programming:
  - Class definition and `__init__` constructors
  - Instance attributes and methods
  - Real-world examples (Car class with `brand`, `model`, `year` attributes)
  - Method invocation patterns

---

## 📝 Module 2: NLP with NLTK

Comprehensive NLP preprocessing pipeline using **NLTK**, **Scikit-learn**, and **Gensim**:

### Text Preprocessing

| Notebook | Technique | Description |
|----------|-----------|-------------|
| `tokenization example.ipynb` | **Tokenization** | Word tokenization, sentence tokenization, and word frequency distribution using `nltk.tokenize` |
| `stemming_preprocessing.ipynb` | **Stemming** | Porter Stemmer and Lancaster Stemmer for word root extraction. Includes full text classification pipeline with stemming |
| `lemitization.ipynb` | **Lemmatization** | WordNet Lemmatizer with POS tagging for context-aware root form extraction |
| `stopwords.ipynb` | **Stopword Removal** | Removing common English words using NLTK's stopword corpus, combining with tokenization |
| `name_entity.ipynb` | **Named Entity Recognition** | Extracting entities (persons, organizations, locations) using `nltk.ne_chunk` with IOB tagging |

### Feature Engineering

| Notebook | Technique | Description |
|----------|-----------|-------------|
| `bow.ipynb` | **Bag of Words** | `CountVectorizer` to convert text to numerical features. Includes SMS spam classification using Multinomial Naive Bayes with accuracy evaluation |
| `tfidf.ipynb` | **TF-IDF** | `TfidfVectorizer` for weighted text representation. Builds a spam classifier and compares performance with BoW approach |
| `word2vec.ipynb` | **Word2Vec** | Dense word embeddings using Gensim's Word2Vec. Captures semantic relationships between words |

### SMS Spam Classification Pipeline
```
Raw SMS Text → Tokenization → Stopword Removal → Stemming/Lemmatization
     → Feature Extraction (BoW / TF-IDF) → Naive Bayes Classifier → Prediction
```

---

## 🤖 Module 3: SimpleRNN — IMDB Sentiment Analysis

**End-to-end deep learning project** for movie review sentiment classification.

### Dataset
- **IMDB Movie Reviews Dataset** — 50,000 movie reviews labeled as Positive or Negative
- Loaded via `tensorflow.keras.datasets.imdb`
- Vocabulary size: **10,000 most frequent words**

### Model Architecture

```
Input (Text Review)
    ↓
Word Embedding Layer (128-dim)
    ↓
SimpleRNN Layer (128 units, ReLU activation)
    ↓
Dense Layer (1 unit, Sigmoid activation)
    ↓
Output: Positive (>0.5) / Negative (≤0.5)
```

### Notebooks

| Notebook | Purpose |
|----------|---------|
| `embedding.ipynb` | Explores Keras `Embedding` layer — converting word indices to dense vectors. Demonstrates how embeddings capture semantic meaning |
| `SimpleRNN.ipynb` | **Core training notebook** — Builds and trains the SimpleRNN model on IMDB. Includes data preprocessing (padding sequences to 500 tokens), model compilation (binary crossentropy + Adam), training with validation, and accuracy/loss visualization |
| `prediction.ipynb` | Model evaluation on test data. Loads the trained `.h5` model and runs inference on sample reviews |

### Deployment (`main.py`)
The trained model is deployed as an interactive web app using **Streamlit**:

```python
# User enters a movie review → preprocessed → SimpleRNN prediction → sentiment output
```

Features:
- Text input area for movie reviews
- Real-time sentiment classification (Positive/Negative)
- Prediction confidence score display

### Pipeline Architecture

```
┌─────────┐    ┌────────────────┐    ┌──────────┐    ┌────────────┐    ┌────────────┐
│ Dataset  │───→│ Feature Eng.   │───→│ SimpleRNN│───→│ .h5 Model  │───→│ Streamlit  │
│ (IMDB)   │    │ (Word2Vec/Emb) │    │ Training │    │ File       │    │ Web App    │
└─────────┘    └────────────────┘    └──────────┘    └────────────┘    └────────────┘
```

---

## 🖥️ Module 4: Streamlit Web Apps

Learning Streamlit for ML model deployment:

- **`app.py`** — Basic Streamlit app demonstrating:
  - `st.title()`, `st.write()` for text display
  - DataFrame rendering with Pandas
  - Interactive line charts with random data

- **`widgets.py`** — Streamlit interactive widgets:
  - `st.text_input()` — User name input
  - `st.slider()` — Age selection (0–100)
  - `st.selectbox()` — Programming language picker
  - DataFrame display with custom data

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.x |
| **NLP** | NLTK, Gensim, Scikit-learn |
| **Deep Learning** | TensorFlow, Keras |
| **Data Processing** | NumPy, Pandas |
| **Visualization** | Matplotlib, Seaborn |
| **Deployment** | Streamlit |
| **Development** | Jupyter Notebook, Google Colab |

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Mananfrfr/Movie_Review_Prediction_RNN.git
cd Movie_Review_Prediction_RNN
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
pip install tensorflow gensim nltk scikit-learn
```

### 4. Download NLTK Data
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('maxent_ne_chunker')
nltk.download('words')
```

---

## 🚀 Usage

### Run the Sentiment Analysis Web App
```bash
cd SimpleRNN_Project
streamlit run main.py
```
This launches a local Streamlit server where you can input movie reviews and get real-time sentiment predictions.

### Run Streamlit Demo Apps
```bash
cd Streamlit
streamlit run app.py        # Basic demo
streamlit run widgets.py    # Widgets demo
```

### Explore Notebooks
Open any `.ipynb` file in Jupyter Notebook or Google Colab to explore the code interactively.

---

## 📊 Results

### IMDB Sentiment Analysis Model
- **Architecture**: SimpleRNN with Word Embeddings
- **Dataset**: 50,000 IMDB movie reviews (25K train / 25K test)
- **Feature Representation**: Word2Vec / Keras Embedding Layer
- **Sequence Length**: 500 tokens (padded)
- **Activation**: ReLU (hidden), Sigmoid (output)
- **Loss Function**: Binary Crossentropy
- **Optimizer**: Adam

### SMS Spam Classification
- **Models**: Multinomial Naive Bayes
- **Features**: Bag of Words, TF-IDF
- **Dataset**: SMS Spam Collection (5,574 messages)

---

## 📜 License

This project is open source and available for educational purposes.

---

<p align="center">
  <b>Built with ❤️ as part of a Gen AI learning journey</b>
</p>
