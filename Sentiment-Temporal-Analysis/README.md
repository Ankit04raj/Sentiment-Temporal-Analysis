# Social Media Sentiment & Temporal Analysis

Original notebook-based data science project by Ankit Raj, exploring social media emotions, sentiment and temporal patterns using VADER, NLP and machine learning.

## Original workflow
- Data cleaning, data quality and timestamp features.
- VADER positive, negative, neutral and compound scores; five-level and three-level sentiment.
- Platform, geographic, temporal and engagement visualizations.
- Word frequency, word clouds and correlation analysis.
- TF-IDF, KNN (k = 5, 10, 15, 20), numeric/metadata KNN, binary sentiment experiments.
- Logistic regression, random forest, gradient boosting, SVM, naive Bayes and optional XGBoost model comparison.

## Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```
Open `ANALYSIS.ipynb` or `aismm.ipynb` from the project root and run cells in order. Set DATASET in the loading cell to either original CSV file. NLTK downloads its language resources on first run. Optional XGBoost: `pip install xgboost`.

## Files
- `ANALYSIS.ipynb`: original EDA and model comparison, corrected.
- `aismm.ipynb`: original extended KNN experiments, corrected.
- `sentimentdataset.csv` (732 rows) and `sentimentdataset_10000.csv` (10,000 rows): both restored byte-for-byte from original Git commit.
- `notebook_models.py`: shared model comparison helpers.
- `analysis.py`: optional separate annotation-based benchmark from earlier update; not a replacement for the original VADER workflow.
- `tests/`: tests for the auxiliary benchmark and shared helpers.

## Interpretation
VADER-derived labels are pseudo-labels, not independently validated human ground truth. Accuracy against them measures agreement with VADER, not real-world sentiment accuracy. The expanded dataset has repeated texts and malformed timestamps; retain it for exploratory experiments, not independent validation. Metadata-only KNN excludes VADER scores; held-out KNN comparisons are exploratory, not final tuned-model estimates. Likes plus retweets measure total engagement, not an impression-based engagement rate. Verify dataset provenance and license before publication.

See [AUDIT.md](AUDIT.md) for restoration and verification.
