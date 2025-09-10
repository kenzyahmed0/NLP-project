import streamlit as st
import joblib

# تحميل الموديلات
stock_model = joblib.load("src//models//stock_model.pkll")
tfidf_vectorizer = joblib.load("src//models//tfidf_vectorizer.pkl")

twitter_model = joblib.load("src//models//twitter_model.pkll")
#twitter_vectorizer = joblib.load("src//models//twitter_vectorizer.pkll")

st.title(" Sentiment Analysis App")

# اختيار نوع البيانات
option = st.selectbox("Choose dataset:", ["Stock News", "Twitter"])

text_input = st.text_area("Enter text:")


if st.button("Predict") and text_input:
    if option == "Stock News":
        X_input = tfidf_vectorizer.transform([text_input])
        prediction = stock_model.predict(X_input)[0]
    else:  # Twitter
        X_input = tfidf_vectorizer.transform([text_input])
        prediction = twitter_model.predict(X_input)[0]

    st.success(f"Prediction: {prediction}")

