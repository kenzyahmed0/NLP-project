import pandas as pd
import spacy
import os

print(" Starting spaCy preprocessing...")

# Debug info
print("Current working directory:", os.getcwd())

# 1️⃣ Load spaCy model
nlp = spacy.load("en_core_web_sm")

# 2️⃣ Dataset path
data_path = r"C:\Users\KENZY\Downloads\NLP data\stock_news.csv"


# Check if file exists
if not os.path.exists(data_path):
    print(f" File not found: {data_path}")
    exit()

# 3️⃣ Load dataset
df = pd.read_csv(data_path)

print("Dataset loaded. Shape:", df.shape)
print(df.head())

# 4️⃣ Preprocessing function
def spacy_preprocess(text):
    doc = nlp(text)
    tokens = [token.lemma_.lower() for token in doc if not token.is_stop and not token.is_punct]
    return " ".join(tokens)

# 5️⃣ Apply preprocessing
df["cleaned_headline"] = df["headline"].astype(str).apply(spacy_preprocess)

# 6️⃣ Show first example
print("\n Before preprocessing:")
print(df["headline"].iloc[0])

print("\n After preprocessing:")
print(df["cleaned_headline"].iloc[0])

# 7️⃣ Save cleaned dataset
df.to_csv("data/stock_news_cleaned.csv", index=False)
print("\n Preprocessed dataset saved as 'data/stock_news_cleaned.csv'")
