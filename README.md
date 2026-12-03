# Social Media Sentiment & Temporal Analysis

A reproducible Python data-science project examining social-media emotions, sentiment distributions,
monthly changes, platform/country differences and engagement. The original notebooks and datasets
remain available for historical reference; use the corrected pipeline for reported results.

## Quick start (Python 3.10+)

```bash
git clone https://github.com/Ankit04raj/Sentiment-Temporal-Analysis.git
cd Sentiment-Temporal-Analysis
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python analysis.py
```

On Windows activate with `.venv\Scripts\activate`. Run the expanded dataset separately:
`python analysis.py --input sentimentdataset_10000.csv --output results/expanded`.

## Methodology

1. Validate schema, normalize text identity and metadata, parse timestamps as UTC (timezone assumption), remove duplicate post records and flag conflicting labels.
2. Preserve the original emotion and map only explicitly selected emotion labels to positive, neutral or negative. Unmapped emotions are reported, not assumed neutral.
3. Analyze monthly post counts, class proportions and net sentiment (positive share minus negative share). Empty months have zero counts and missing proportions. Invalid timestamps are excluded only from temporal analyses.
4. Aggregate platform, country and engagement metrics; engagement is likes plus retweets, missing values remain missing.
5. Train a word/bigram TF-IDF logistic regression classifier using dataset-derived labels. Exact normalized text cannot cross the stratified 75/25 split; vocabulary is fitted on training data only. Compare with a majority-class baseline, report accuracy, per-class precision/recall/F1, macro F1 and confusion matrices.

## Outputs

The generated `results/` folder contains quality and evaluation JSON, monthly sentiment CSV, platform and country distributions, engagement and original emotion summaries, and a temporal PNG chart.

## Research validity and limitations

- The original 732-row dataset is the primary experimental dataset. Its labels are supplied dataset annotations, not independently validated ground truth. Exact source URL and license are not documented in the original repository; verify both before redistribution or publication.
- The 10,000-row dataset has only 4,095 distinct normalized texts and many malformed timestamps. Its provenance and independence are unverified. Treat it as exploratory, not as external validation.
- The conservative mapping excludes ambiguous emotions; results describe the mapped subset, not all posts.
- Exact deduplication does not eliminate paraphrases. Random split is not a future-time or external-platform validation. English-oriented TF-IDF cannot reliably handle multilingual posts, sarcasm or domain shift.
- Historical notebooks use VADER-derived labels, include target-derived features in KNN and hard-coded example evaluation scores. They are not evidence of independent model performance. Do not cite their accuracy values as validated results.
- Engagement and sentiment associations do not establish causation. This project analyzes historical CSVs, not live social media feeds.

See [AUDIT.md](AUDIT.md) for observed findings and validation results.
