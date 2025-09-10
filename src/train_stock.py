import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

# 1. تحميل البيانات
df = pd.read_csv("data/stock_news.csv")



print(df.head())

# 2. تجهيز البيانات
X = df["headline"]   # النصوص بعد التنضيف
y = df["label"]          # الليبل (Positive / Neutral / Negative)

# 3. تقسيم Train/Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. تحويل النصوص إلى أرقام باستخدام TF-IDF
tfidf = TfidfVectorizer(stop_words="english", max_features=5000) 
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 5. تدريب الموديل
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# 6. التقييم
y_pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\n Classification Report:\n", classification_report(y_test, y_pred))

sample = ["Tesla shares jump after strong earnings report"]  
sample_tfidf = tfidf.transform(sample)   # تحويل النص لـ TF-IDF  
print(" Prediction:", model.predict(sample_tfidf))

# 8. حفظ الموديل والـ vectorizer عشان نستخدمهم في Streamlit
from pathlib import Path

BASE_DIR = Path(__file__).parent
(BASE_DIR / "models").mkdir(exist_ok=True)

joblib.dump(model, BASE_DIR / "models" / "sentiment_model.pkl")
joblib.dump(tfidf, BASE_DIR / "models" / "tfidf_vectorizer.pkl")

print("Model and vectorizer saved in /models/")
