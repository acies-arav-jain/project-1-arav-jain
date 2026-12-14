import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.metrics import score_classifier


def baseline(n_gram_range: tuple = (1, 1)):
    model = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=n_gram_range)),
        ('classifier', LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])
    return model

def validate_ngram_range(min_ngram: int, max_ngram: int) -> tuple:
    if min_ngram < 1 or max_ngram < 1:
        raise ValueError("N-gram sizes must be positive integers.")
    if min_ngram > max_ngram:
        raise ValueError("Minimum n-gram size cannot be greater than maximum n-gram size.")
    return (min_ngram, max_ngram)

def latency(model, texts, n_requests = 50):
    """
    Measure the latency of the model for a given number of requests.

    Args:
        model: The trained model to be evaluated.
        texts: A list of input texts to be used for prediction.
        n_requestes: The number of requests to measure latency for (default: 50).
    """
    latencies = []
    for text in texts.iloc[:n_requests]:
        start_time = time.perf_counter()
        model.predict([text])
        end_time = time.perf_counter()
        latencies.append((end_time - start_time)*1000)  # Convert to milliseconds

    median_latency = np.median(latencies)
    slowest_95_latency = np.percentile(latencies, 95)

    return median_latency, slowest_95_latency

def main():
    parser = argparse.ArgumentParser(
        description="""Train and Measure the performance of TF-IDF+Logistic Regression baseline."""
    )
    parser.add_argument(
        "--min-ngram",
        type=int,
        default=1,
        help="Minimum n-gram size for TF-IDF vectorization (default: 1)"
    )
    parser.add_argument(
        "--max-ngram",
        type=int,
        default=1,
        help="Maximum n-gram size for TF-IDF vectorization (default: 1)"
    )

    args = parser.parse_args()
    n_gram_range = validate_ngram_range(args.min_ngram, args.max_ngram)

    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data"
    train_df = pd.read_csv(data_dir / "train.csv")
    # val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    X_train, y_train = train_df["text"], train_df["label"]
    # X_val, y_val = val_df["text"], val_df["label"]
    X_test, y_test = test_df["text"], test_df["label"]

    model = baseline(n_gram_range)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    results = score_classifier(
        y_true=y_test,
        y_pred=y_pred,
        labels=list(train_df["label"].unique())
    )

    print(f"\nN-gram range: {n_gram_range}")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1: {results['macro_f1']:.4f}")

    print("\nClassification Report:")
    print(results["classification_report"])

    print("\nConfusion Matrix:")
    print("Labels:", results["matrix_labels"])
    print(results["confusion_matrix"])

    median_latency, slowest_95_latency = latency(model, X_test, n_requests=50)
    print(f"\nMedian Latency: {median_latency:.4f} ms")
    print(f"Slowest 95th Percentile Latency: {slowest_95_latency:.4f} ms")

    predictions_df = pd.DataFrame({
        "text":X_test.to_numpy(),
        "actual_label":y_test.to_numpy(),
        "predicted_label":y_pred
    })

    mistakes = predictions_df[predictions_df["actual_label"] != predictions_df["predicted_label"]]
    print(f"\nTotal number of incorrect predictions = {len(mistakes)}")
    print("\nIncorrect Predictions:")
    print(mistakes.to_string(index=False))

if __name__ == "__main__":
    main()