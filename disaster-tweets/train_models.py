"""
STEP 1 - Train and compare the models
-------------------------------------
Run this file ONCE:   python train_models.py

What it does:
  1. Loads the tweets from data/train.csv
  2. Cleans the text
  3. Turns the text into numbers with TF-IDF
  4. Trains 4 different algorithms and compares them
  5. Saves the models + charts in the "models" folder (used by app.py)
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save charts as images (no window)
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, ConfusionMatrixDisplay)

from text_cleaning import clean_text


# ---------------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------------
df = pd.read_csv("data/train.csv")
print("Number of tweets:", len(df))
print("Disaster (1) vs not disaster (0):")
print(df["target"].value_counts(), "\n")


# ---------------------------------------------------------------
# 2. Clean the text (the function is in text_cleaning.py:
#    lowercase, remove links, @mentions, numbers and symbols)
# ---------------------------------------------------------------
df["clean_text"] = df["text"].apply(clean_text)
print("Example of cleaning:")
print("  before:", df["text"].iloc[0])
print("  after :", df["clean_text"].iloc[0], "\n")


# ---------------------------------------------------------------
# 3. Split: 80% to train, 20% to test
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test, text_train, text_test = train_test_split(
    df["clean_text"], df["target"], df["text"],
    test_size=0.2, random_state=42, stratify=df["target"])


# ---------------------------------------------------------------
# 4. Text -> numbers with TF-IDF
#    Each word gets a score: high if it is frequent in this tweet
#    but rare in the other tweets (= an important word).
# ---------------------------------------------------------------
vectorizer = TfidfVectorizer(stop_words="english",   # ignore "the", "is", ...
                             ngram_range=(1, 2),     # single words + pairs of words
                             min_df=2)               # ignore words seen only once
X_train_vec = vectorizer.fit_transform(X_train)      # learn the vocabulary on train only
X_test_vec = vectorizer.transform(X_test)
print("Vocabulary size:", len(vectorizer.vocabulary_), "\n")


# ---------------------------------------------------------------
# 5. The 4 algorithms we compare
# ---------------------------------------------------------------
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    # LinearSVC has no probability, the "Calibrated" wrapper adds one
    "SVM": CalibratedClassifierCV(LinearSVC()),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

results = []
for name, model in models.items():
    model.fit(X_train_vec, y_train)              # learn from the training tweets
    pred = model.predict(X_test_vec)             # guess the test tweets
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    })
    print(f"{name:20s} accuracy = {results[-1]['Accuracy']:.3f}   F1 = {results[-1]['F1']:.3f}")

results = pd.DataFrame(results).round(3)
best_name = results.sort_values("F1", ascending=False).iloc[0]["Model"]
print("\nBest model (highest F1):", best_name)


# ---------------------------------------------------------------
# 6. Charts for the report and the app
# ---------------------------------------------------------------
ax = results.set_index("Model")[["Accuracy", "F1"]].plot(
    kind="bar", figsize=(8, 5), color=["#4C72B0", "#DD8452"], rot=0)
ax.set_ylim(0, 1)
ax.set_title("Comparison of the 4 algorithms")
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f")
plt.tight_layout()
plt.savefig("models/comparison.png", dpi=120)
plt.close()

ConfusionMatrixDisplay.from_estimator(
    models[best_name], X_test_vec, y_test,
    display_labels=["Not disaster", "Disaster"], cmap="Blues")
plt.title(f"Confusion matrix - {best_name}")
plt.tight_layout()
plt.savefig("models/confusion_matrix.png", dpi=120)
plt.close()


# ---------------------------------------------------------------
# 7. Save everything for the app
# ---------------------------------------------------------------
joblib.dump(vectorizer, "models/vectorizer.pkl")
joblib.dump(models, "models/models.pkl")
results.to_csv("models/results.csv", index=False)
# test tweets (never seen in training) for the "live alert feed"
pd.DataFrame({"text": text_test, "target": y_test}).to_csv(
    "models/test_tweets.csv", index=False)

print("\nDone! Everything is saved in the 'models' folder.")
print("Now run:  streamlit run app.py")
