import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.baseline import latency, validate_ngram_range
from app.metrics import score_classifier


def linear_svc(n_gram_range: tuple = (1, 1)):
    model = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=n_gram_range)),
        ('classifier', LinearSVC(
            max_iter=1000,
            random_state=42
        ))
    ])
    return model

def main():
    parser = argparse.ArgumentParser(
        description="""Train and Evaluate the performance of a TF-IDF + Linear SVC model.""")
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

    model = linear_svc(n_gram_range)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    results = score_classifier(
        y_test,
        y_pred,
        labels=list(train_df["label"].unique()))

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