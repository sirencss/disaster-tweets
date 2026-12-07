"""
STEP 2 - The app (GUI)
----------------------
Run:   streamlit run app.py
(run train_models.py first, the app uses the saved models)

4 pages:
  1. Check a tweet      -> prediction + confidence + the words that decided
  2. Model comparison   -> results of the 4 algorithms
  3. Live alert feed    -> tweets arrive one by one, alert on disasters
  4. Check a file       -> upload a CSV of tweets, predict all of them
"""

import time
import pandas as pd
import joblib
import streamlit as st

from text_cleaning import clean_text

st.set_page_config(page_title="Disaster Alert", page_icon="🚨", layout="centered")


# ---------------------------------------------------------------
# Load the saved models (only once, thanks to the cache)
# ---------------------------------------------------------------
@st.cache_resource
def load_models():
    vectorizer = joblib.load("models/vectorizer.pkl")
    models = joblib.load("models/models.pkl")
    return vectorizer, models

vectorizer, models = load_models()
results = pd.read_csv("models/results.csv")
best_name = results.sort_values("F1", ascending=False).iloc[0]["Model"]


def predict(text, model_name):
    """Returns (1 or 0, probability that it is a disaster)."""
    vec = vectorizer.transform([clean_text(text)])
    proba = models[model_name].predict_proba(vec)[0][1]
    return int(proba >= 0.5), proba


def highlight_words(text):
    """
    Colors each word using the weights of the Logistic Regression:
    positive weight -> pushes towards 'disaster' (red)
    negative weight -> pushes towards 'not disaster' (green)
    """
    weights = dict(zip(vectorizer.get_feature_names_out(),
                       models["Logistic Regression"].coef_[0]))
    html = []
    for word in str(text).split():
        w = weights.get(clean_text(word), 0)
        if w > 0.5:
            html.append(f"<span style='background:#ff8a8a;padding:2px 4px;border-radius:4px'>{word}</span>")
        elif w < -0.5:
            html.append(f"<span style='background:#8be08b;padding:2px 4px;border-radius:4px'>{word}</span>")
        else:
            html.append(word)
    return " ".join(html)


# ---------------------------------------------------------------
# Sidebar: menu
# ---------------------------------------------------------------
st.sidebar.title("🚨 Disaster Alert")
page = st.sidebar.radio("Menu", ["🔍 Check a tweet", "📊 Model comparison",
                                 "📡 Live alert feed", "📁 Check a file"])
model_name = st.sidebar.selectbox("Algorithm", list(models.keys()),
                                  index=list(models.keys()).index(best_name))
st.sidebar.caption(f"Best model on the test set: **{best_name}**")


# ---------------------------------------------------------------
# Page 1: check one tweet
# ---------------------------------------------------------------
if page == "🔍 Check a tweet":
    st.title("🔍 Is this tweet about a real disaster?")
    tweet = st.text_area("Type or paste a tweet:",
                         "Forest fire near the city, people are being evacuated")

    if st.button("Analyze", type="primary") and tweet.strip():
        label, proba = predict(tweet, model_name)
        if label == 1:
            st.error(f"🚨 **REAL DISASTER** — {proba:.0%} sure")
        else:
            st.success(f"✅ **Not a disaster** — {1 - proba:.0%} sure")
        st.progress(float(proba), text=f"Disaster probability: {proba:.0%}")

        st.subheader("Why? The words that decided")
        st.markdown(highlight_words(tweet), unsafe_allow_html=True)
        st.caption("🟥 pushes towards *disaster*   🟩 pushes towards *not disaster* "
                   "(weights of the Logistic Regression)")

        st.subheader("What do the other algorithms say?")
        rows = []
        for n in models:
            l, p = predict(tweet, n)
            rows.append({"Algorithm": n,
                         "Verdict": "🚨 Disaster" if l else "✅ Not disaster",
                         "Disaster probability": f"{p:.0%}"})
        st.table(pd.DataFrame(rows))


# ---------------------------------------------------------------
# Page 2: comparison of the 4 algorithms
# ---------------------------------------------------------------
elif page == "📊 Model comparison":
    st.title("📊 Comparison of the 4 algorithms")
    st.dataframe(results, hide_index=True, width="stretch")
    st.image("models/comparison.png")
    st.image("models/confusion_matrix.png", width=450)
    st.markdown("""
- **Accuracy**: % of tweets correctly classified.
- **Precision**: when the model says *disaster*, how often it is right.
- **Recall**: % of real disasters the model found.
- **F1**: balance between precision and recall (used to pick the best model).
""")


# ---------------------------------------------------------------
# Page 3: live alert feed (simulation with unseen test tweets)
# ---------------------------------------------------------------
elif page == "📡 Live alert feed":
    st.title("📡 Live alert feed")
    st.write("Tweets arrive one by one, like on a real monitoring screen. "
             "The app raises an alert each time it detects a real disaster.")
    n = st.slider("Number of tweets", 5, 50, 15)
    speed = st.slider("Seconds between tweets", 0.2, 3.0, 1.0)

    if st.button("▶️ Start monitoring", type="primary"):
        tweets = pd.read_csv("models/test_tweets.csv").sample(n)
        counter = st.empty()
        alerts, correct = 0, 0
        for i, row in enumerate(tweets.itertuples(), start=1):
            label, proba = predict(row.text, model_name)
            correct += int(label == row.target)
            if label == 1:
                alerts += 1
                st.error(f"🚨 **ALERT** ({proba:.0%}) — {row.text}")
                st.toast("🚨 New disaster detected!")
            else:
                st.info(f"✅ ({1 - proba:.0%}) — {row.text}")
            counter.metric("Alerts raised", f"{alerts} / {i} tweets")
            time.sleep(speed)
        st.success(f"Monitoring finished: {correct}/{n} correct predictions.")


# ---------------------------------------------------------------
# Page 4: predict a whole file
# ---------------------------------------------------------------
elif page == "📁 Check a file":
    st.title("📁 Check many tweets at once")
    st.write("Upload a CSV file with a column named **text** (for example Kaggle's test.csv).")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        data = pd.read_csv(file)
        if "text" not in data.columns:
            st.warning("The file needs a column named 'text'.")
        else:
            preds = [predict(t, model_name) for t in data["text"]]
            data["prediction"] = ["Disaster" if p[0] else "Not disaster" for p in preds]
            data["disaster_probability"] = [round(p[1], 2) for p in preds]
            st.metric("Disaster tweets found", f"{sum(p[0] for p in preds)} / {len(data)}")
            st.dataframe(data[["text", "prediction", "disaster_probability"]],
                         width="stretch")
            st.download_button("⬇️ Download results", data.to_csv(index=False),
                               "predictions.csv", "text/csv")
