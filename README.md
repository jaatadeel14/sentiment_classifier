# Intelligent Multi-Class Natural Language Text Sentiment Classifier

A runnable Python NLP project that classifies text into sentiment categories (for example, **positive**, **negative**, and **neutral**) using NLTK preprocessing, TF-IDF features, and a Scikit-learn Logistic Regression classifier.

## Features

- Text cleaning and lowercasing
- English stop-word removal (while retaining `no`, `nor`, and `not` because negation matters)
- Lemmatization with WordNet
- TF-IDF features using unigrams and bigrams
- Multi-class Logistic Regression
- Train/test split with stratification where possible
- Accuracy, precision, recall, macro F1-score, classification report, and confusion matrix
- Custom sentence prediction
- Optional user-provided CSV dataset
- Saves trained model and evaluation artifacts under `outputs/`

## Requirements

- Python 3.10 or newer recommended
- Internet connection on the first run so NLTK can download its language resources

## Setup (Windows / VS Code)

Open this folder in VS Code, then open Terminal and run:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python sentiment_classifier.py
```

If PowerShell blocks activation, run the project without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe sentiment_classifier.py
```

## Predict your own sentence

```bash
python sentiment_classifier.py --text "I love the app, but customer support was slow."
```

The script trains the model and then predicts the sentence. It prints the predicted class and class scores.

## Use your own dataset

Create `data/reviews.csv` with exactly these column names:

```csv
text,label
"The delivery was excellent",positive
"The service was awful",negative
"The order arrived on Monday",neutral
```

Then run:

```bash
python sentiment_classifier.py --dataset data/reviews.csv
```

Use enough labeled examples for every class. For a meaningful evaluation, prefer a large, representative dataset with a held-out test set and avoid duplicate or near-duplicate examples across splits.

## Output files

After a successful run:

- `outputs/sentiment_model.joblib` — trained pipeline
- `outputs/evaluation_report.txt` — metrics and classification report
- `outputs/confusion_matrix.csv` — confusion matrix

## Methodology

1. Load labeled text.
2. Clean and tokenize the English text.
3. Remove stop words and lemmatize.
4. Convert the cleaned text into TF-IDF features.
5. Fit Logistic Regression on the training set.
6. Evaluate on the held-out test set.
7. Predict a sentiment for user-entered text.

## Important limitation

The included starter dataset is tiny and intended only to make the code runnable immediately. Scores from it are **not** reliable evidence of real-world performance. For a portfolio or academic submission, use a larger, documented dataset, report its source and license, compare a baseline model, and include the actual results from your run. This implementation uses English preprocessing; multilingual Urdu, Turkish, or Romanian text needs language-appropriate preprocessing and evaluation.

## Suggested GitHub description

**A Python NLP project for multi-class sentiment classification using NLTK preprocessing, TF-IDF vectorization, and Scikit-learn Logistic Regression, evaluated with F1-score and a confusion matrix.**
