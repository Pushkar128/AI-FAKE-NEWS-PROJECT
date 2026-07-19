import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from preprocessing import clean_text


print("Loading Dataset...")

df = pd.read_csv("data/WELFake_Dataset.csv")

df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")
df["content"] = df["title"] + " " + df["text"]

df["clean_text"] = df["content"].apply(clean_text)

y = df["label"]


# Load TF-IDF Vectorizer
vectorizer = pickle.load(open("models/tfidf_vectorizer.pkl", "rb"))
X = vectorizer.transform(df["clean_text"])

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "KNN": "models/knn.pkl",
    "Random Forest": "models/random_forest.pkl",
    "Neural Network": "models/neural_network.pkl"
}

print("\n==============================")

for name, path in models.items():

    print(f"\n{name}")

    model = pickle.load(open(path, "rb"))

    pred = model.predict(X_test)

    print("Accuracy :", round(accuracy_score(y_test, pred),4))
    print("Precision:", round(precision_score(y_test, pred),4))
    print("Recall   :", round(recall_score(y_test, pred),4))
    print("F1 Score :", round(f1_score(y_test, pred),4))

    print("\nConfusion Matrix")

    print(confusion_matrix(y_test, pred))

    print("\nClassification Report")

    print(classification_report(y_test, pred))

print("\nEvaluation Completed Successfully!")