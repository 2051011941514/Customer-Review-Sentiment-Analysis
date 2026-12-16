import re
import pandas as pd
import nltk
import matplotlib.pyplot as plt

from nltk.tokenize import TreebankWordTokenizer
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# Download the NLTK stopword list if it is not already available.
try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    STOP_WORDS = set(stopwords.words("english"))

tokenizer = TreebankWordTokenizer()
stemmer = PorterStemmer()

def preprocess_text(text):
    """Lowercase, tokenize, remove punctuation/stopwords, and stem words."""
    text = str(text).lower()
    tokens = tokenizer.tokenize(text)
    cleaned_tokens = [
        stemmer.stem(token)
        for token in tokens
        if re.search(r"[a-z]", token) and token not in STOP_WORDS
    ]
    return " ".join(cleaned_tokens)

def main():
    print("\\n=== Customer Review Sentiment Analysis ===")
    data = pd.read_csv("reviews.csv")

    data = data.dropna(subset=["review", "sentiment"])
    data["clean_review"] = data["review"].apply(preprocess_text)

    X_train, X_test, y_train, y_test = train_test_split(
        data["clean_review"],
        data["sentiment"],
        test_size=0.25,
        random_state=42,
        stratify=data["sentiment"]
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\\nTest accuracy: {accuracy:.2%}")
    print("\\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    ConfusionMatrixDisplay.from_predictions(y_test, predictions)
    plt.title("Sentiment Model - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("Saved confusion matrix to confusion_matrix.png")

    print("\\nTry your own review. Type 'exit' to stop.")
    while True:
        review = input("\\nEnter a customer review: ").strip()
        if review.lower() == "exit":
            break
        if not review:
            print("Please enter some text.")
            continue

        cleaned = preprocess_text(review)
        vectorized = vectorizer.transform([cleaned])
        sentiment = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]
        confidence = probabilities.max()

        print(f"Predicted sentiment: {sentiment.upper()}")
        print(f"Model confidence: {confidence:.1%}")
        print("(This is a learning demo; predictions may be wrong.)")

if __name__ == "__main__":
    main()
