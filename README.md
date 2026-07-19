# 📰 AI-Powered Fake News Detection Using Text Classification

## 📌 Overview

Fake news spreads rapidly across digital platforms and can significantly impact public opinion. This project builds a complete Machine Learning pipeline to classify news articles as **Real** or **Fake** using Natural Language Processing (NLP) techniques and multiple Machine Learning algorithms.

The system performs data preprocessing, feature extraction, model training, evaluation, exploratory data analysis, and deployment through a Streamlit web application.

---

## 🎯 Objectives

- Detect fake news automatically using Machine Learning.
- Perform complete NLP preprocessing.
- Compare multiple feature extraction techniques.
- Train and evaluate different ML algorithms.
- Deploy the best-performing model using Streamlit.

---

## 📂 Dataset

**Dataset:** WELFake Dataset (Kaggle)

Contains:
- News Title
- News Article
- Label (0 = Real, 1 = Fake)

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Gensim (Word2Vec)
- Matplotlib
- WordCloud
- Streamlit
- Pickle

---

## 📖 Project Workflow

1. Data Collection
2. Data Cleaning
3. Text Preprocessing
4. Feature Engineering
5. Exploratory Data Analysis
6. Model Training
7. Model Evaluation
8. Streamlit Deployment

---

## 🧹 Text Preprocessing

- Lowercase conversion
- Remove punctuation
- Remove special characters
- Remove stopwords
- Tokenization
- Lemmatization
- Combine title and article text

---

## 🔍 Feature Engineering

### Bag of Words
- CountVectorizer

### TF-IDF
- TfidfVectorizer

### Word Embeddings
- Word2Vec (Gensim)

---

## 🤖 Machine Learning Models

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest
- Multi-Layer Perceptron (Neural Network)

---

## 📊 Exploratory Data Analysis

- Class Distribution
- Article Length Distribution
- Top 20 Frequent Words
- Word Cloud

---

## 📈 Results

### TF-IDF Results

| Model | Accuracy |
|---------|---------|
| Logistic Regression | **94.17%** |
| KNN | **71.26%** |
| Random Forest | **95.01%** |
| Neural Network | **94.27%** |

### Word2Vec Results

| Model | Accuracy |
|---------|---------|
| Logistic Regression | **91.65%** |
| KNN | **91.37%** |
| Random Forest | **93.26%** |
| Neural Network | **95.46%** |

---

## 🏆 Best Models

- **Random Forest + TF-IDF : 95.01%**
- **Neural Network + Word2Vec : 95.46%**

Both feature extraction techniques were evaluated. Word2Vec captured semantic relationships between words, while TF-IDF provided highly effective statistical representations for classical machine learning models.

---

## 📁 Project Structure

```
AI_Fake_News_Detection/
│
├── data/
│   └── WELFake_Dataset.csv
│
├── models/
│   ├── random_forest.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── word2vec.model
│   └── word2vec_features.pkl
│
├── outputs/
│   ├── class_distribution.png
│   ├── article_length.png
│   ├── top_words.png
│   └── wordcloud.png
│
├── preprocessing.py
├── feature_engineering.py
├── embeddings.py
├── train_models.py
├── train_word2vec.py
├── evaluate.py
├── eda.py
├── app.py
├── requirements.txt
└── README.md
```

---

## ▶️ Installation

```bash
git clone <repository_url>

cd AI_Fake_News_Detection

python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt
```

---

## ▶️ Run Project

### Preprocessing

```bash
python preprocessing.py
```

### Feature Engineering

```bash
python feature_engineering.py
```

### Word Embeddings

```bash
python embeddings.py
```

### Train Models

```bash
python train_models.py
```

### Train Word2Vec Models

```bash
python train_word2vec.py
```

### Exploratory Data Analysis

```bash
python eda.py
```

### Run Streamlit App

```bash
streamlit run app.py
```

---

## 📊 Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

---

## 🚀 Future Scope

- BERT and Transformer-based embeddings
- Live News API integration
- Explainable AI (XAI)
- Multilingual fake news detection
- Real-time browser extension

---

## 👨‍💻 Author

**Pushkar Goud**

B.Tech CSE (Data Science)

Swami Vivekananda Institute of Technology

Summer Internship Program in AI & ML 2026