import pandas as pd
import pickle

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def load_data():
    """
    Load preprocessed dataset.
    """
    df = pd.read_csv("data/WELFake_Dataset.csv")

    # Handle missing values
    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")

    # Combine title and text
    df["content"] = df["title"] + " " + df["text"]

    # Import preprocessing function
    from preprocessing import clean_text

    # Clean text
    df["clean_text"] = df["content"].apply(clean_text)

    return df


def bag_of_words(df):
    """
    Create Bag of Words features.
    """

    bow = CountVectorizer(
        max_features=5000,
        stop_words="english"
    )

    X_bow = bow.fit_transform(df["clean_text"])

    pickle.dump(
        bow,
        open("models/bow_vectorizer.pkl", "wb")
    )

    print("Bag of Words Shape:", X_bow.shape)

    return X_bow


def tfidf_features(df):
    """
    Create TF-IDF features.
    """

    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )

    X_tfidf = tfidf.fit_transform(df["clean_text"])

    pickle.dump(
        tfidf,
        open("models/tfidf_vectorizer.pkl", "wb")
    )

    print("TF-IDF Shape:", X_tfidf.shape)

    return X_tfidf


if __name__ == "__main__":

    print("Loading Dataset...")
    data = load_data()

    print("\nGenerating Bag of Words...")
    X_bow = bag_of_words(data)

    print("\nGenerating TF-IDF...")
    X_tfidf = tfidf_features(data)

    print("\nFeature Engineering Completed Successfully!")