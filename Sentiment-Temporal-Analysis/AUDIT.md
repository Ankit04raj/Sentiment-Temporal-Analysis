# Targeted restoration and audit

Restored both original CSVs and notebook workflows from commit f616b1f504730a6a3d9a8ab09ae4bfd4db105232. Dataset bytes are unchanged. Existing visualization sections and model families were retained.

Corrections: local CSV path, timestamp coercion, original labels retained separately, undefined text cleanup, missing engagement totals, mislabeled engagement rate, TF-IDF training-only fit, exact-text deduplication, VADER-score exclusion from metadata KNN, actual cross-validation/model results in place of hard-coded examples, actual confusion matrix and feature importance where available. Stale notebook outputs cleared.

The original expanded dataset has 4,095 distinct normalized texts and malformed timestamps. It remains available; interpret results cautiously. VADER pseudo-label agreement is not human-validated accuracy.

Verification: Python syntax checked on all notebook cells; auxiliary benchmark and model helper tested. Full notebook execution could not be verified because NLTK, Plotly, WordCloud and Colorama were unavailable and package installation was blocked in this environment.
