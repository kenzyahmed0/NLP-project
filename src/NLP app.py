import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 1. تحميل البيانات وتدريب الموديل
# -------------------------------
@st.cache_resource
def train_model():
    df = pd.read_csv("stock_news.csv")  # ملفك

    X = df["headline"]
    y = df["label"]

    # تقسيم البيانات
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # TF-IDF
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # الموديل
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    # التقييم
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    return model, tfidf, acc, report, cm, y_test.unique()

model, tfidf, acc, report, cm, labels = train_model()

# -------------------------------
# 2. واجهة Streamlit
# -------------------------------
st.title("Stock News Sentiment Classifier")

st.subheader("Model Performance")
st.write(f"**Accuracy:** {acc:.2f}")

# Classification Report
st.write("**Classification Report:**")
st.dataframe(pd.DataFrame(report).transpose())

# Confusion Matrix
st.write("**Confusion Matrix:**")
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# -------------------------------
# 3. Prediction on new headline
# -------------------------------
st.subheader("Try Your Own Headline 📰")
headline = st.text_input("Type a stock news headline:")

if st.button("Predict"):
    if headline.strip() == "":
        st.warning("Please enter a headline first.")
    else:
        headline_tfidf = tfidf.transform([headline])
        prediction = model.predict(headline_tfidf)[0]

        if prediction == "Positive":
            st.success(f"Prediction: {prediction}")
        elif prediction == "Negative":
            st.error(f"Prediction: {prediction}")
        else:
            st.info(f"Prediction: {prediction}")
