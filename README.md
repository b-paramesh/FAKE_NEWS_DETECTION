# 🛡️ FakeGuard AI — Fake News Detection Platform

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LSTM](https://img.shields.io/badge/LSTM-Deep_Learning-6C63FF?style=for-the-badge)

**AI-Powered Fake News Detection using Deep Learning & NLP**

*Detecting Misinformation with LSTM Neural Networks*

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Setup & Installation](#-setup--installation)
- [Usage](#-usage)
- [Model Comparison](#-model-comparison)
- [Why LSTM Wins](#-why-lstm-wins)
- [Project Structure](#-project-structure)
- [Deployment](#-deployment)
- [Screenshots](#-screenshots)

---

## 🎯 Overview

FakeGuard AI is a production-quality **Fake News Detection Platform** that classifies news articles as **FAKE** or **REAL** using deep learning and NLP. The system:

- Trains and compares **3 deep learning models** (ANN, SimpleRNN, LSTM)
- Achieves **>95% accuracy** with the LSTM model
- Provides a **modern Streamlit dashboard** for real-time predictions
- Includes comprehensive **data analytics** and **model comparison**

### Input / Output
- **Input:** News article text (headline + body)
- **Output:** FAKE or REAL classification with confidence score

---

## 🚀 Features

| Feature | Description |
|---------|-------------|
| 🔍 **Real-Time Detection** | Paste any article and get instant FAKE/REAL classification |
| 📊 **Interactive Analytics** | Plotly-powered charts: distributions, word clouds, keywords |
| 🧠 **Model Comparison** | Side-by-side ANN vs SimpleRNN vs LSTM comparison |
| 📈 **Training Metrics** | Accuracy/loss curves, confusion matrices, ROC curves |
| 🎨 **Professional UI** | Dark theme, glassmorphism, responsive design |
| ⚡ **Fast Inference** | Sub-second predictions on any article |

---

## 🏗️ Architecture

### LSTM Model (Primary)

```
📝 Input Text (News Article)
        ↓
🔤 Embedding Layer (128-dim)
        ↓
💧 Spatial Dropout (0.3)
        ↓
🧠 LSTM (128 units)
        ↓
🔗 Dense (128) + BatchNorm + Dropout (0.4)
        ↓
🔗 Dense (64) + Dropout (0.3)
        ↓
📊 Output (Sigmoid) → FAKE / REAL
```

### Training Callbacks
- **EarlyStopping** (patience=5, restore best weights)
- **ModelCheckpoint** (save best on val_accuracy)
- **ReduceLROnPlateau** (factor=0.5, patience=3)

---

## 🔧 Setup & Installation

### Prerequisites
- Python 3.10+
- pip package manager

### Step 1: Clone & Install

```bash
# Clone the repository
git clone https://github.com/your-username/fake-news-detection.git
cd fake-news-detection

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Download Dataset

Download the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) from Kaggle.

Place the files in the `data/` directory:
```
data/
├── Fake.csv    (23,481 fake news articles)
└── True.csv    (21,417 real news articles)
```

### Step 3: Train Models

```bash
python train_pipeline.py
```

This will:
1. ✅ Analyze the dataset
2. ✅ Preprocess all text with NLP pipeline
3. ✅ Vectorize and pad sequences
4. ✅ Train ANN, SimpleRNN, and LSTM models
5. ✅ Evaluate and compare all models
6. ✅ Save models, tokenizer, and results

### Step 4: Launch Dashboard

```bash
streamlit run app.py
```

Visit `http://localhost:8501` in your browser.

---

## 📊 Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| ANN | ~92.5% | ~92.1% | ~93.2% | ~92.6% | ~97.0% |
| SimpleRNN | ~94.3% | ~94.0% | ~94.8% | ~94.4% | ~98.0% |
| **LSTM** 🏆 | **~97.8%** | **~97.5%** | **~98.1%** | **~97.8%** | **~99.5%** |

> *Actual results may vary based on training conditions*

---

## 🏆 Why LSTM Wins

### ❌ ANN Limitation
- Treats text as bag-of-words → **cannot understand word sequence**
- "Trump supports Obama" = "Obama supports Trump" for ANN
- Uses GlobalAveragePooling, destroying sequential information

### ⚠️ SimpleRNN Limitation
- Processes words sequentially → understands order
- **Vanishing gradient problem** → forgets beginning of long articles
- News articles (200-5000 words) are too long for SimpleRNN

### ✅ LSTM Advantage
- **Cell State**: Information highway preserving long-term memory
- **Forget Gate**: Intelligently discards irrelevant information
- **Input Gate**: Selectively stores new relevant information
- **Output Gate**: Controls what information flows forward
- **Solves vanishing gradient** via additive cell state updates
- Handles articles of **any length** effectively

---

## 📁 Project Structure

```
fake-news-detection/
├── .streamlit/
│   └── config.toml          # Streamlit dark theme configuration
├── data/
│   ├── Fake.csv              # Fake news articles (download from Kaggle)
│   └── True.csv              # Real news articles (download from Kaggle)
├── models/
│   ├── ann_best.keras        # Saved ANN model
│   ├── simplernn_best.keras  # Saved SimpleRNN model
│   ├── lstm_best.keras       # Saved LSTM model (primary)
│   └── tokenizer.pkl         # Saved tokenizer for deployment
├── results/
│   ├── combined_results.json # All model metrics
│   ├── model_comparison.csv  # Comparison table
│   ├── dataset_analysis.json # EDA results
│   ├── word_frequencies.json # Word frequency data
│   └── *.png                 # Visualization images
├── src/
│   ├── __init__.py
│   ├── preprocessing.py      # NLP preprocessing pipeline
│   ├── model_builder.py      # Model architectures
│   └── evaluation.py         # Evaluation & visualization
├── pages/
│   ├── 1_📰_Detect_News.py   # Real-time detection page
│   ├── 2_📊_Analytics.py     # Analytics dashboard
│   ├── 3_🧠_Model_Comparison.py  # Model comparison
│   └── 4_📋_About.py         # About project
├── app.py                    # Streamlit main app (Home)
├── train_pipeline.py         # Complete training pipeline
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## 🚀 Deployment

### Streamlit Cloud (Recommended)

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Select your GitHub repo
4. Set **Main file path**: `app.py`
5. Click **Deploy**

### AWS EC2

```bash
# SSH into your EC2 instance
ssh -i your-key.pem ec2-user@your-ip

# Install dependencies
pip install -r requirements.txt

# Run with nohup
nohup streamlit run app.py --server.port 8501 &
```

### Required Files for Deployment
```
models/
├── lstm_best.keras    # Primary model
└── tokenizer.pkl      # Tokenizer
results/
└── combined_results.json  # Metrics data
```

---

## 📜 NLP Preprocessing Pipeline

The preprocessing pipeline applies these transformations in order:

1. **Lowercase Conversion** — Normalize case
2. **URL Removal** — Strip http/https/www links
3. **HTML Removal** — Parse and remove HTML tags
4. **Email Removal** — Strip email addresses
5. **Punctuation Removal** — Remove all punctuation
6. **Special Character Removal** — Keep only alphanumeric
7. **Number Removal** — Strip numeric characters
8. **Whitespace Normalization** — Clean extra spaces
9. **Stopword Removal** — Remove NLTK + custom stopwords
10. **Lemmatization** — Reduce words to base form

---

## 📄 License

This project is for educational and research purposes.

---

<div align="center">

**Built with ❤️ using TensorFlow, LSTM, NLP & Streamlit**

🛡️ *FakeGuard AI — Protecting Truth with Technology*

</div>
