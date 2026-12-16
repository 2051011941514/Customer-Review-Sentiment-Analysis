# Customer Review Sentiment Analysis (NLP)

A small, runnable beginner NLP project. It preprocesses English customer reviews,
converts text into TF-IDF features, trains a Logistic Regression classifier,
evaluates it, and lets you enter your own reviews.

## Files
- `main.py` - complete Python application
- `reviews.csv` - small labelled demonstration dataset
- `requirements.txt` - required Python packages
- `run.bat` - Windows launcher

## Run on Windows
1. Install Python 3.10 or newer.
2. Extract this project ZIP.
3. Open the extracted folder in Command Prompt or VS Code.
4. Run:

   ```bash
   python -m pip install -r requirements.txt
   python main.py
   ```

   Alternatively, double-click `run.bat`.

The first run may download the NLTK English stopword list. An internet connection
may be needed for that download.

## What the project does
1. Reads labelled customer reviews from `reviews.csv`.
2. Lowercases and tokenizes text.
3. Removes punctuation and English stopwords.
4. Applies stemming with NLTK PorterStemmer.
5. Converts text into numerical TF-IDF features.
6. Trains a Logistic Regression sentiment classifier.
7. Prints test metrics and saves `confusion_matrix.png`.
8. Accepts new reviews and predicts positive or negative sentiment.

## Important limitation
The included dataset is deliberately small and created for demonstration.
The test score is not evidence of real-world performance. For a serious project,
replace `reviews.csv` with a larger, representative, labelled review dataset and
evaluate it on data that was not used during development.

This version is for English text, not Marathi. Marathi needs suitable language
preprocessing and a Marathi-labelled dataset/model.
