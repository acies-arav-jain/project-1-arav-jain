import pytest

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from app.baseline import baseline, validate_ngram_range


def test_baseline_returns_pipeline():
    model = baseline()

    assert isinstance(model, Pipeline)


def test_baseline_contains_tfidf_vectorizer():
    model = baseline()

    assert isinstance(model.named_steps["tfidf"], TfidfVectorizer)


def test_baseline_contains_logistic_regression_classifier():
    model = baseline()

    assert isinstance(model.named_steps["classifier"], LogisticRegression)


def test_baseline_default_ngram_range():
    model = baseline()

    assert model.named_steps["tfidf"].ngram_range == (1, 1)


@pytest.mark.parametrize(
    "ngram_range",
    [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 2),
    ],
)
def test_baseline_accepts_different_ngram_ranges(ngram_range):
    model = baseline(ngram_range)

    assert model.named_steps["tfidf"].ngram_range == ngram_range


def test_baseline_can_train_and_predict():
    X_train = [
        "I want to track my delivery",
        "Where is my package",
        "I need help with my payment",
        "My payment was declined",
        "I want to cancel my order",
        "Please cancel my purchase",
    ]

    y_train = [
        "SHIPPING",
        "SHIPPING",
        "PAYMENT",
        "PAYMENT",
        "CANCEL",
        "CANCEL",
    ]

    X_test = [
        "Track my package",
        "Help with my payment",
        "Cancel my order",
    ]

    model = baseline()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert len(predictions) == len(X_test)
    assert set(predictions).issubset(set(y_train))


def test_baseline_uses_expected_parameters():
    model = baseline()

    classifier = model.named_steps["classifier"]

    assert classifier.max_iter == 1000
    assert classifier.random_state == 42


def test_valid_ngram_range():
    assert validate_ngram_range(1, 1) == (1, 1)
    assert validate_ngram_range(1, 2) == (1, 2)
    assert validate_ngram_range(1, 3) == (1, 3)
    assert validate_ngram_range(2, 2) == (2, 2)


def test_min_ngram_less_than_one():
    with pytest.raises(ValueError):
        validate_ngram_range(0, 2)


def test_max_ngram_less_than_min_ngram():
    with pytest.raises(ValueError):
        validate_ngram_range(3, 2)