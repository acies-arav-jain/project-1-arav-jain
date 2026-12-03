import pytest

from app.baseline import validate_ngram_range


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