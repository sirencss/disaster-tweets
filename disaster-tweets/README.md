# 🚨 Disaster Alert — NLP with Disaster Tweets

Mini project — Souici Syrine — Mohamed Khider University, Biskra

The app reads a tweet and predicts whether it is about a **real disaster** or not.
It compares 4 machine learning algorithms and has a graphical interface (Streamlit).

Dataset: [Kaggle — Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started/)

## Features
- Text cleaning + TF-IDF
- Comparison of 4 algorithms: Naive Bayes, Logistic Regression, SVM, Random Forest
- **Check a tweet**: verdict, confidence and the words that decided (highlighted)
- **Model comparison**: scores, bar chart, confusion matrix
- **Live alert feed**: tweets arrive one by one, an alert is raised on each disaster
- **Check a file**: predict a whole CSV of tweets and download the results

## How to run
1. Download `train.csv` from the Kaggle page and put it in the `data` folder.
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Train the models (once):
   ```
   python train_models.py
   ```
4. Start the app:
   ```
   streamlit run app.py
   ```

## Files
| File | Role |
|---|---|
| `text_cleaning.py` | cleans the tweets |
| `train_models.py` | trains and compares the 4 algorithms, saves the models and charts |
| `app.py` | the graphical interface |
