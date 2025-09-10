import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ✅ تحميل الموارد الخاصة بـ NLTK (مرة واحدة)
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

# 1. قراءة البيانات
df = pd.read_csv("stock_news.csv")   # اسم ملف الـ CSV بتاعك
print(df.head())

# 2. تجهيز stopwords و lemmatizer
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# 3. دالة للتنضيف preprocessing
def preprocess_text(text):
    # تحويل النص لصغير
    tokens = word_tokenize(str(text).lower())
    
    # إزالة stopwords والرموز
    filtered = [w for w in tokens if w.isalpha() and w not in stop_words]
    
    # Lemmatization
    lemmas = [lemmatizer.lemmatize(w) for w in filtered]
    
    return " ".join(lemmas)   # نرجع نص نظيف

# 4. تطبيق التنضيف على عمود الـ headlines
df["clean_headline"] = df["headline"].apply(preprocess_text)

# 5. نعرض أول 5 عينات
print(df[["headline", "clean_headline", "label"]].head())
