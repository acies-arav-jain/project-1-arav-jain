# tests/test_linear_svc.py

import pytest

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from app.linear_svc import linear_svc


def test_linear_svc_returns_pipeline():
    model = linear_svc()

    assert isinstance(model, Pipeline)


def test_linear_svc_contains_tfidf_vectorizer():
    model = linear_svc()

    assert isinstance(model.named_steps["tfidf"], TfidfVectorizer)


def test_linear_svc_contains_linear_svc_classifier():
    model = linear_svc()

    assert isinstance(model.named_steps["classifier"], LinearSVC)


def test_linear_svc_default_ngram_range():
    model = linear_svc()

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
def test_linear_svc_accepts_different_ngram_ranges(ngram_range):
    model = linear_svc(ngram_range)

    assert model.named_steps["tfidf"].ngram_range == ngram_range


def test_linear_svc_can_train_and_predict():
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

    model = linear_svc()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert len(predictions) == len(X_test)
    assert set(predictions).issubset(set(y_train))


def test_linear_svc_uses_expected_parameters():
    model = linear_svc()

    classifier = model.named_steps["classifier"]

    assert classifier.max_iter == 1000
    assert classifier.random_state == 42