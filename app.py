import streamlit as st
import pickle

from preprocessing import clean_text

# -------------------------------
# Load Model and Vectorizer
# -------------------------------

model = pickle.load(open("models/random_forest.pkl", "rb"))
vectorizer = pickle.load(open("models/tfidf_vectorizer.pkl", "rb"))

# -------------------------------
# UI
# -------------------------------

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰"
)

st.title("📰 AI Fake News Detection")
st.write("Enter a news article below to check whether it is Real or Fake.")

news = st.text_area(
    "Paste News Article",
    height=250
)

if st.button("Predict"):

    if news.strip() == "":
        st.warning("Please enter some news text.")
    else:

        cleaned = clean_text(news)

        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]

        probability = model.predict_proba(vector).max()

        if prediction == 1:
            st.error("🚨 Fake News")
        else:
            st.success("✅ Real News")

        st.write(f"Confidence: **{probability*100:.2f}%**")