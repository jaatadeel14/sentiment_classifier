Place your own labeled dataset here as a CSV file, for example `reviews.csv`.

Required columns:
- `text`: the raw sentence/review
- `label`: sentiment class (e.g. positive, negative, neutral)

Example:
text,label
"The delivery was excellent",positive
"The service was awful",negative
"The order arrived on Monday",neutral

Then run:
python sentiment_classifier.py --dataset data/reviews.csv
