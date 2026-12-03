"""Reproducible social media sentiment and temporal analysis."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

LABELS = {
    **dict.fromkeys("positive joy happiness happy love gratitude grateful excitement enjoyment satisfaction optimism enthusiasm contentment elation euphoria pride hope hopeful amusement admiration appreciation affection".split(), "positive"),
    **dict.fromkeys("negative anger anxiety despair grief sad sadness hate fear frustration frustrated disappointment disappointed disgust loneliness sorrow shame regret heartbreak suffering jealousy envy bitterness".split(), "negative"),
    "neutral": "neutral",
}
CLASSES = ["negative", "neutral", "positive"]


def prepare(raw):
    d = raw.copy()
    d.columns = d.columns.str.strip().str.lower()
    required = {"text", "sentiment", "timestamp"}
    if not required <= set(d.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(d.columns))}")
    d["text"] = d.text.fillna("").astype(str).str.strip()
    d["emotion"] = d.sentiment.fillna("").astype(str).str.strip()
    d["label"] = d.emotion.str.lower().map(LABELS)
    d["timestamp"] = pd.to_datetime(d.timestamp, errors="coerce", utc=True)
    d["text_key"] = d.text.str.lower().str.replace(r"\s+", " ", regex=True)
    d = d[d.text.ne("")].copy()
    # Exclude conflicting labels for identical normalized text from supervised evaluation.
    conflicts = d.groupby("text_key").label.nunique()
    conflict_keys = conflicts[conflicts > 1].index
    for col in ("platform", "country"):
        d[col] = d[col].fillna("Unknown").astype(str).str.strip() if col in d else "Unknown"
    for col in ("likes", "retweets"):
        d[col] = pd.to_numeric(d[col], errors="coerce").where(lambda s: s >= 0) if col in d else float("nan")
    d["engagement"] = d.likes + d.retweets
    before = len(d)
    d = d.drop_duplicates(["text_key", "timestamp", "platform", "emotion"]).copy()
    d["conflicting_label"] = d.text_key.isin(conflict_keys)
    quality = {"raw_rows": len(raw), "blank_text": len(raw)-before,
               "duplicate_posts_removed": before-len(d), "invalid_timestamp": int(d.timestamp.isna().sum()),
               "unmapped_emotions": int(d.label.isna().sum()), "conflicting_text_groups": len(conflict_keys),
               "retained_posts": len(d), "unique_normalized_text": d.text_key.nunique()}
    return d, quality


def temporal(d, frequency="MS"):
    valid = d.dropna(subset=["timestamp", "label"])
    counts = valid.groupby([pd.Grouper(key="timestamp", freq=frequency), "label"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=CLASSES, fill_value=0)
    if not counts.empty:
        counts = counts.reindex(pd.date_range(counts.index.min(), counts.index.max(), freq=frequency), fill_value=0)
        counts.index.name = "timestamp"
    counts["total"] = counts[CLASSES].sum(axis=1)
    for label in CLASSES:
        counts[label+"_share"] = counts[label] / counts.total.where(counts.total > 0)
    counts["net_sentiment"] = counts.positive_share - counts.negative_share
    return counts


def evaluate(d):
    data = d[d.label.notna() & ~d.conflicting_label].drop_duplicates("text_key")
    train, test = train_test_split(data, test_size=.25, random_state=42, stratify=data.label)
    assert not set(train.text_key) & set(test.text_key)
    models = {"majority_baseline": DummyClassifier(strategy="most_frequent"),
              "tfidf_logistic": make_pipeline(TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True),
                                             LogisticRegression(max_iter=1000, class_weight="balanced"))}
    report = {"train": len(train), "test": len(test), "models": {}}
    for name, model in models.items():
        model.fit(train.text, train.label)
        pred = model.predict(test.text)
        report["models"][name] = {"metrics": classification_report(test.label, pred, labels=CLASSES, output_dict=True, zero_division=0),
                                  "confusion_matrix": confusion_matrix(test.label, pred, labels=CLASSES).tolist()}
    return report, models["tfidf_logistic"]


def run(source, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d, quality = prepare(pd.read_csv(source))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    trend = temporal(d)
    trend.to_csv(output/"monthly_sentiment.csv")
    d.groupby(["platform", "label"]).size().unstack(fill_value=0).to_csv(output/"platform_sentiment.csv")
    d.groupby(["country", "label"]).size().unstack(fill_value=0).to_csv(output/"country_sentiment.csv")
    d.groupby("label").engagement.agg(["count","mean","median"]).to_csv(output/"engagement.csv")
    d.groupby("emotion").size().sort_values(ascending=False).to_csv(output/"emotion_counts.csv")
    report, _ = evaluate(d)
    for name, value in [("quality", quality), ("evaluation", report)]:
        (output/f"{name}.json").write_text(json.dumps(value, indent=2))
    fig, axes = plt.subplots(2, 1, figsize=(12,7), sharex=True)
    trend[CLASSES].plot(ax=axes[0], title="Monthly mapped post counts")
    trend[[x+"_share" for x in CLASSES]].plot(ax=axes[1], title="Monthly sentiment share (missing periods omitted)")
    axes[1].set_ylim(0,1)
    fig.tight_layout()
    fig.savefig(output/"temporal.png", dpi=140)
    plt.close(fig)
    print(json.dumps(quality, indent=2))
    print("Metrics:", {n: round(v["metrics"]["macro avg"]["f1-score"], 3) for n,v in report["models"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="sentimentdataset.csv")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    run(args.input, args.output)
