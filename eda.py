import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
from preprocessing import clean_text

# Load dataset
df = pd.read_csv("data/WELFake_Dataset.csv")

# Combine title + text
df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
df["clean_text"] = df["content"].apply(clean_text)

# -----------------------------
# 1. Class Distribution
# -----------------------------
plt.figure(figsize=(6,4))
df["label"].value_counts().plot(kind="bar")
plt.xticks([0,1],["Real","Fake"])
plt.title("Class Distribution")
plt.xlabel("News Type")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/class_distribution.png")
plt.close()

# -----------------------------
# 2. Article Length
# -----------------------------
df["length"] = df["clean_text"].apply(lambda x: len(x.split()))

plt.figure(figsize=(8,5))
plt.hist(df["length"], bins=40)
plt.title("Article Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("outputs/article_length.png")
plt.close()

# -----------------------------
# 3. Top 20 Words
# -----------------------------
words = " ".join(df["clean_text"]).split()

counter = Counter(words)

common = counter.most_common(20)

labels = [i[0] for i in common]
values = [i[1] for i in common]

plt.figure(figsize=(12,5))
plt.bar(labels, values)
plt.xticks(rotation=60)
plt.title("Top 20 Frequent Words")
plt.tight_layout()
plt.savefig("outputs/top_words.png")
plt.close()

# -----------------------------
# 4. Word Cloud
# -----------------------------
wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(" ".join(df["clean_text"]))

plt.figure(figsize=(12,6))
plt.imshow(wordcloud)
plt.axis("off")
plt.tight_layout()
plt.savefig("outputs/wordcloud.png")
plt.close()

print("EDA Completed Successfully!")