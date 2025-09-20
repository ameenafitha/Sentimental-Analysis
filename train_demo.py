# train_demo.py
import re, random, joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# 1) Create a tiny synthetic dataset (100 positive + 100 negative)
positive = [
    "I loved the movie", "Amazing film with great acting",
    "Fantastic story", "Wonderful experience", "A masterpiece"
]
negative = [
    "I hated the movie", "Terrible film, waste of time",
    "Awful and boring", "Worst movie ever", "Poor acting and bad story"
]

reviews = positive*20 + negative*20  # repeat to make 200 samples
labels = ["positive"]*100 + ["negative"]*100

df = pd.DataFrame({"review": reviews, "sentiment": labels})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# 2) Clean text
def clean(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

df["processed"] = df["review"].apply(clean)

# 3) Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    df["processed"], df["sentiment"],
    test_size=0.2, random_state=42, stratify=df["sentiment"]
)

# 4) TF-IDF feature extraction
tfidf = TfidfVectorizer(max_features=500)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 5) Train Logistic Regression
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_tfidf, y_train)

print("✅ Training complete.")
print("Test accuracy:", model.score(X_test_tfidf, y_test))

# 6) Save model + vectorizer
joblib.dump(model, "best_model_demo.pkl")
joblib.dump(tfidf, "tfidf_demo.pkl")
print("💾 Saved best_model_demo.pkl and tfidf_demo.pkl")
