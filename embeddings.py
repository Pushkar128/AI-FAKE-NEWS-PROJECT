import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import pickle

# Load cleaned dataset
df = pd.read_csv("data/WELFake_Dataset.csv")
# Tokenize
df["content"] = (
    df["title"].fillna("") + " " + df["text"].fillna("")
)

from preprocessing import clean_text
df["clean_text"] = df["content"].apply(clean_text)

sentences = [word_tokenize(text) for text in df["clean_text"]]

# Train Word2Vec
w2v_model = Word2Vec(
    sentences,
    vector_size=100,
    window=5,
    min_count=2,
    workers=4
)

# Save model
w2v_model.save("models/word2vec.model")

# Average Word2Vec vectors
def document_vector(doc):
    words = word_tokenize(doc)
    vectors = [
        w2v_model.wv[word]
        for word in words
        if word in w2v_model.wv
    ]

    if len(vectors) == 0:
        return np.zeros(100)

    return np.mean(vectors, axis=0)

X_embeddings = np.array(
    [document_vector(text) for text in df["clean_text"]]
)

with open("models/word2vec_features.pkl", "wb") as f:
    pickle.dump(X_embeddings, f)

print("Word2Vec embeddings created successfully!")