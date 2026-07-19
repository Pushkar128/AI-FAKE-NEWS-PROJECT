import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


# -------------------------------
# Load Dataset
# -------------------------------
print("Loading Dataset...")

df = pd.read_csv("data/WELFake_Dataset.csv")

df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")
df["content"] = df["title"] + " " + df["text"]

from preprocessing import clean_text

df["clean_text"] = df["content"].apply(clean_text)

y = df["label"]


# -------------------------------
# Load TF-IDF Vectorizer
# -------------------------------
print("Loading TF-IDF Vectorizer...")

tfidf = pickle.load(open("models/tfidf_vectorizer.pkl", "rb"))

X = tfidf.transform(df["clean_text"])


# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "KNN":
        KNeighborsClassifier(n_neighbors=5),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

    "Neural Network":
        MLPClassifier(
            hidden_layer_sizes=(100,),
            max_iter=20,
            random_state=42
        )
}


os.makedirs("models", exist_ok=True)

results = {}


for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    print(f"{name} Accuracy : {acc:.4f}")

    results[name] = acc

    filename = name.lower().replace(" ", "_") + ".pkl"

    pickle.dump(
        model,
        open(f"models/{filename}", "wb")
    )


print("\n==============================")
print("Training Completed")
print("==============================")

for k, v in results.items():
    print(f"{k} : {v:.4f}")