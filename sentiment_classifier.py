
"""

Intelligent Multi-Class Natural Language Text Sentiment Classifier
A complete, runnable NLP project using NLTK + TF-IDF + Scikit-learn.

Quick start:
    python -m pip install -r requirements.txt
    python sentiment_classifier.py

Optional:
    python sentiment_classifier.py --text "The delivery was excellent!"
    python sentiment_classifier.py --dataset data/reviews.csv
Dataset CSV format: text,label (labels such as positive, negative, neutral)

"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import check_is_fitted

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "sentiment_model.joblib"
REPORT_PATH = OUTPUT_DIR / "evaluation_report.txt"
MATRIX_PATH = OUTPUT_DIR / "confusion_matrix.csv"

# Small, balanced starter dataset so the project runs immediately without a download.
# For serious evaluation, replace/extend it with a larger, independently sourced dataset.
STARTER_DATA = [
    ("I absolutely love this product, it works perfectly", "positive"),
    ("The service was excellent and the staff were helpful", "positive"),
    ("Amazing quality and very fast delivery", "positive"),
    ("This is the best purchase I have made", "positive"),
    ("The app is easy to use and looks beautiful", "positive"),
    ("I am happy with the results and would recommend it", "positive"),
    ("Fantastic experience, everything was smooth", "positive"),
    ("Great value for money and reliable performance", "positive"),
    ("The support team solved my issue quickly", "positive"),
    ("Really good product, I am impressed", "positive"),
    ("The food tasted delicious and fresh", "positive"),
    ("The update made the software much better", "positive"),
    ("I enjoyed the experience from beginning to end", "positive"),
    ("Wonderful customer service and friendly people", "positive"),
    ("It works well and meets all my expectations", "positive"),
    ("The quality is outstanding for this price", "positive"),
    ("Very pleased with this purchase", "positive"),
    ("The movie was entertaining and beautifully made", "positive"),
    ("Excellent results and a simple setup", "positive"),
    ("I would gladly buy this again", "positive"),
    ("I hate this product, it stopped working", "negative"),
    ("The service was awful and the staff were rude", "negative"),
    ("Terrible quality and extremely slow delivery", "negative"),
    ("This is the worst purchase I have made", "negative"),
    ("The app is confusing and constantly crashes", "negative"),
    ("I am disappointed and would not recommend it", "negative"),
    ("Horrible experience, nothing worked properly", "negative"),
    ("Poor value for money and unreliable performance", "negative"),
    ("The support team ignored my issue", "negative"),
    ("Really bad product, I regret buying it", "negative"),
    ("The food tasted stale and unpleasant", "negative"),
    ("The update made the software much worse", "negative"),
    ("I disliked the experience from beginning to end", "negative"),
    ("Awful customer service and unhelpful people", "negative"),
    ("It fails often and does not meet expectations", "negative"),
    ("The quality is disappointing for this price", "negative"),
    ("Very unhappy with this purchase", "negative"),
    ("The movie was boring and poorly made", "negative"),
    ("Bad results and a difficult setup", "negative"),
    ("I would never buy this again", "negative"),
    ("The package arrived on Tuesday", "neutral"),
    ("The product is available in three sizes", "neutral"),
    ("The service starts at nine in the morning", "neutral"),
    ("I received an email about my order", "neutral"),
    ("The app has a settings menu and a profile page", "neutral"),
    ("The meeting is scheduled for next Monday", "neutral"),
    ("This model comes in black and white", "neutral"),
    ("The store is located near the main road", "neutral"),
    ("The report contains five sections", "neutral"),
    ("The device weighs around two kilograms", "neutral"),
    ("The company released a new version this month", "neutral"),
    ("My order number is listed on the receipt", "neutral"),
    ("The website includes a contact form", "neutral"),
    ("The class begins at ten thirty", "neutral"),
    ("The box contains a cable and a manual", "neutral"),
    ("The product was launched in 2023", "neutral"),
    ("The office is open from Monday to Friday", "neutral"),
    ("The screen measures six inches", "neutral"),
    ("The instructions describe how to install the app", "neutral"),
    ("The package includes two replacement parts", "neutral"),
]


def download_nltk_resources() -> None:
    """Ensure the NLTK resources required by preprocessing are available."""
    resources = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for resource_path, package in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            print(f"Downloading NLTK resource: {package}")
            try:
                nltk.download(package, quiet=False)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not download NLTK resource '{package}'. "
                    "Check your internet connection and retry."
                ) from exc


class TextPreprocessor:
    """Lowercase, tokenize, remove English stop words, and lemmatize tokens."""

    def __init__(self) -> None:
        download_nltk_resources()
        self.stop_words = set(stopwords.words("english"))
        # Preserve negation because it strongly affects sentiment.
        self.stop_words.discard("no")
        self.stop_words.discard("nor")
        self.stop_words.discard("not")
        self.lemmatizer = WordNetLemmatizer()

    def __call__(self, texts):
        return [self.clean(text) for text in texts]

    def clean(self, text: str) -> str:
        text = str(text).lower()
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        text = re.sub(r"[^a-z\s']", " ", text)
        tokens = re.findall(r"[a-z']+", text)
        cleaned = []
        for token in tokens:
            token = token.strip("'")
            if not token or token in self.stop_words:
                continue
            lemma = self.lemmatizer.lemmatize(token)
            cleaned.append(lemma)
        return " ".join(cleaned)


def load_dataset(csv_path: str | None) -> pd.DataFrame:
    if csv_path:
        path = Path(csv_path)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        df = pd.read_csv(path)
        if not {"text", "label"}.issubset(df.columns):
            raise ValueError("CSV must contain two columns named 'text' and 'label'.")
        df = df[["text", "label"]].dropna()
    else:
        df = pd.DataFrame(STARTER_DATA, columns=["text", "label"])

    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["text"].str.strip().ne("") & df["label"].ne("")]
    if df["label"].nunique() < 2:
        raise ValueError("Dataset must contain at least two distinct sentiment labels.")
    return df


def build_pipeline(preprocessor: TextPreprocessor) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", FunctionTransformer(preprocessor, validate=False)),
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )


def evaluate_and_save(model: Pipeline, x_test, y_test, labels: list[str]) -> None:
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro", zero_division=0)
    report = classification_report(
        y_test, predictions, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", encoding="utf-8") as handle:
        handle.write("INTELLIGENT MULTI-CLASS SENTIMENT CLASSIFIER\n")
        handle.write("=" * 48 + "\n")
        handle.write(f"Test samples: {len(y_test)}\n")
        handle.write(f"Accuracy: {accuracy:.4f}\n")
        handle.write(f"Macro F1-score: {macro_f1:.4f}\n\n")
        handle.write("Classification report:\n")
        handle.write(report)
        handle.write("\nNote: a tiny starter dataset is for demonstration only; "
                     "metrics are not a reliable estimate of real-world performance.\n")
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(MATRIX_PATH)

    print("\n=== Evaluation Results ===")
    print(f"Test samples: {len(y_test)}")
    print(f"Accuracy:     {accuracy:.3f}")
    print(f"Macro F1:     {macro_f1:.3f}")
    print("\nClassification report:")
    print(report)
    print(f"Saved report: {REPORT_PATH.relative_to(ROOT)}")
    print(f"Saved confusion matrix: {MATRIX_PATH.relative_to(ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-class text sentiment classifier")
    parser.add_argument("--dataset", help="Optional CSV path with text,label columns")
    parser.add_argument("--text", help="Classify one custom text after training")
    args = parser.parse_args()

    try:
        preprocessor = TextPreprocessor()
        df = load_dataset(args.dataset)
        labels = sorted(df["label"].unique().tolist())

        # Use stratification only when every class has enough rows.
        counts = df["label"].value_counts()
        stratify = df["label"] if counts.min() >= 2 else None
        x_train, x_test, y_train, y_test = train_test_split(
            df["text"],
            df["label"],
            test_size=0.25,
            random_state=42,
            stratify=stratify,
        )

        model = build_pipeline(preprocessor)
        model.fit(x_train, y_train)
        evaluate_and_save(model, x_test, y_test, labels)
        joblib.dump(model, MODEL_PATH)
        print(f"Saved trained model: {MODEL_PATH.relative_to(ROOT)}")

        print("\n=== Try a custom sentence ===")
        sample = args.text or "The product is not good and the delivery was slow."
        prediction = model.predict([sample])[0]
        probabilities = model.predict_proba([sample])[0]
        classes = model.named_steps["classifier"].classes_
        confidence = float(max(probabilities))
        print(f"Text: {sample}")
        print(f"Predicted sentiment: {prediction.upper()}")
        print(f"Model score for predicted class: {confidence:.1%}")
        print("Class scores (not guaranteed calibrated probabilities):")
        for label, score in sorted(zip(classes, probabilities), key=lambda item: -item[1]):
            print(f"  {label:>10}: {score:.1%}")

        print("\nImportant: the included sample dataset is deliberately small. "
              "Use a larger labeled dataset before drawing conclusions or publishing metrics.")
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())




