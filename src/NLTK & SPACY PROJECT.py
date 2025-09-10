# src/train_twitter.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib
from twitter_preprocessing import clean_text, lemmatize_text

from pathlib import Path

BASE_DIR = Path(__file__).parent
(BASE_DIR / "models").mkdir(exist_ok=True)  # ينشئ مجلد models لو مش موجود


# 1. تحميل البيانات
df = pd.read_csv(r"C:\Users\KENZY\Downloads\NLP data\data\tweets.csv\Tweets.csv")
print(df.head())

# العمود اللي فيه النصوص اسمه غالباً 'text' أو 'tweet'
X = df["text"].apply(clean_text).apply(lemmatize_text)
y = df["sentiment"]

   
# 2. تقسيم Train/Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. تحويل النصوص لأرقام
tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 4. تدريب الموديل
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# 5. تقييم
y_pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\n", classification_report(y_test, y_pred))

# 8️⃣ حفظ الموديل والـ vectorizer
joblib.dump(model, BASE_DIR / "models" / "twitter_model.pkl")
joblib.dump(tfidf, BASE_DIR / "models" / "twitter_vectorizer.pkl")


print("✅ Twitter model and vectorizer saved successfully!")