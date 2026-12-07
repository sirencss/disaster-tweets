"""The text cleaning function, shared by train_models.py and app.py."""

import re


def clean_text(text):
    text = str(text).lower()                       # everything in lowercase
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # remove links
    text = re.sub(r"@\w+", " ", text)              # remove @mentions
    text = re.sub(r"&amp;", " and ", text)         # fix the "&" symbol
    text = re.sub(r"[^a-z\s]", " ", text)          # keep only letters
    text = re.sub(r"\s+", " ", text).strip()       # remove extra spaces
    return text
