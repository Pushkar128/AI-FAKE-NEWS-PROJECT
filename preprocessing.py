import re
import string
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources (runs only first time)
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

# Initialize
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """
    Clean and preprocess a news article.
    """

    # Handle missing values
    if pd.isna(text):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize
    words = nltk.word_tokenize(text)

    # Remove stopwords and lemmatize
    cleaned_words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(cleaned_words)


def load_dataset(file_path):
    """
    Load the CSV dataset.
    """

    df = pd.read_csv(file_path)

    # Remove rows with missing text
    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")

# Combine title and article text
    df["content"] = df["title"] + " " + df["text"]

# Clean combined content
    df["clean_text"] = df["content"].apply(clean_text)

    return df


if __name__ == "__main__":

    data = load_dataset("data/WELFake_Dataset.csv")

    print("Dataset Loaded Successfully!")
    print(data[["content", "clean_text", "label"]].head())