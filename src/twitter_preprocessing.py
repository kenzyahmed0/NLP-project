# src/preprocess.py
import re
import string
import spacy

nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    """تنضيف النص"""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)       # شيل لينكات
    text = re.sub(r"@\w+|#\w+", "", text)            # شيل منشن/هاشتاج
    text = text.translate(str.maketrans("", "", string.punctuation))  # شيل punctuation
    return text.strip()

def lemmatize_text(text):
    """تحويل الكلمات للـ lemma"""
    doc = nlp(text)
    return " ".join([token.lemma_ for token in doc if not token.is_stop])
