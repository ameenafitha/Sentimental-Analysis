# predict_demo.py
import joblib

# Load model + vectorizer
model = joblib.load("best_model_demo.pkl")
tfidf = joblib.load("tfidf_demo.pkl")

def predict_sentiment(text):
    vec = tfidf.transform([text])
    pred = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]
    classes = list(model.classes_)
    prob_neg = probs[classes.index("negative")]
    prob_pos = probs[classes.index("positive")]
    return pred, prob_neg, prob_pos

if __name__ == "__main__":
    samples = [
        "This movie was fantastic! I loved it.",
        "Worst movie ever, complete waste of time.",
        "The story was okay, but the acting was great."
    ]
    for s in samples:
        pred, neg, pos = predict_sentiment(s)
        print(f"Review: {s}")
        print(f"Prediction: {pred.upper()} | 😊 Positive: {pos:.2%}, 😞 Negative: {neg:.2%}")
        print("-"*60)
