"""Tokenisation, stopwords, n-grams, TF-IDF maths, cosine properties."""

from __future__ import annotations

import math

import pytest

from resume_job_matcher.text import (
    TfidfVectorizer,
    cosine_similarity,
    ngrams,
    tokenize,
    top_contributing_terms,
)


def test_tokenize_lowercases_and_splits():
    assert tokenize("Python and SQL, Git!") == ["python", "sql", "git"]


def test_tokenize_removes_english_stopwords():
    tokens = tokenize("the candidate has experience with python")
    assert "the" not in tokens
    assert "with" not in tokens
    assert "python" in tokens


def test_tokenize_removes_roman_urdu_stopwords():
    tokens = tokenize("mujhe python aati hai aur main mehnati hun")
    assert "mujhe" not in tokens
    assert "hai" not in tokens
    assert "python" in tokens


def test_tokenize_can_keep_stopwords():
    assert "the" in tokenize("the python", remove_stopwords=False)


def test_tokenize_keeps_skill_like_tokens():
    tokens = tokenize("c++ c# node.js")
    assert "c++" in tokens
    assert "c#" in tokens
    assert "node.js" in tokens


def test_tokenize_empty_and_punctuation_only():
    assert tokenize("") == []
    assert tokenize("!!! ... ???") == []


def test_tokenize_drops_single_letters_but_keeps_digits():
    tokens = tokenize("a b python 3")
    assert "python" in tokens
    assert "3" in tokens
    assert "a" not in tokens


def test_ngrams_unigrams_and_bigrams():
    result = ngrams(["machine", "learning", "engineer"], (1, 2))
    assert "machine" in result
    assert "machine learning" in result
    assert "learning engineer" in result
    assert len(result) == 5


def test_ngrams_rejects_bad_range():
    with pytest.raises(ValueError):
        ngrams(["python"], (2, 1))


def test_tfidf_idf_matches_smoothed_formula():
    # N=2 docs; "python" in both (df=2), "sql" in one (df=1).
    vec = TfidfVectorizer(ngram_range=(1, 1)).fit(
        ["python sql", "python git"]
    )
    assert vec.idf_["python"] == pytest.approx(math.log(3 / 3) + 1)
    assert vec.idf_["sql"] == pytest.approx(math.log(3 / 2) + 1)
    assert vec.idf_["sql"] > vec.idf_["python"]


def test_tfidf_vectors_are_l2_normalised():
    vec = TfidfVectorizer()
    vectors = vec.fit_transform(["python machine learning", "react javascript"])
    for vector in vectors:
        assert math.sqrt(sum(v * v for v in vector.values())) == pytest.approx(1.0)


def test_tfidf_sublinear_tf_dampens_repetition():
    vec = TfidfVectorizer(ngram_range=(1, 1)).fit(["python sql", "git docker"])
    once = vec.transform("python")
    many = vec.transform("python " * 20)
    # Same single term -> same normalised vector; repetition cannot
    # inflate beyond the unit norm.
    assert once == pytest.approx(many)


def test_tfidf_unknown_terms_ignored_and_empty_doc():
    vec = TfidfVectorizer().fit(["python sql"])
    assert vec.transform("kubernetes terraform") == {}
    assert vec.transform("") == {}


def test_tfidf_unfitted_transform_raises():
    with pytest.raises(ValueError):
        TfidfVectorizer().transform("python")


def test_tfidf_fit_empty_raises():
    with pytest.raises(ValueError):
        TfidfVectorizer().fit([])


def test_cosine_identical_vectors_is_one():
    assert cosine_similarity({"a": 1.0, "b": 2.0}, {"a": 1.0, "b": 2.0}) == pytest.approx(1.0)


def test_cosine_orthogonal_vectors_is_zero():
    assert cosine_similarity({"a": 1.0}, {"b": 1.0}) == 0.0


def test_cosine_known_value():
    # a=(1,0), b=(1,1): cos = 1/sqrt(2)
    assert cosine_similarity({"x": 1.0}, {"x": 1.0, "y": 1.0}) == pytest.approx(
        1 / math.sqrt(2)
    )


def test_cosine_empty_vector_is_zero():
    assert cosine_similarity({}, {"a": 1.0}) == 0.0
    assert cosine_similarity({"a": 1.0}, {}) == 0.0


def test_cosine_is_symmetric_and_bounded():
    a, b = {"python": 0.8, "sql": 0.6}, {"python": 0.5, "git": 0.5}
    assert cosine_similarity(a, b) == pytest.approx(cosine_similarity(b, a))
    assert 0.0 <= cosine_similarity(a, b) <= 1.0


def test_top_contributing_terms_order_and_limit():
    a = {"python": 0.9, "sql": 0.4, "git": 0.1}
    b = {"python": 0.9, "sql": 0.4, "docker": 0.2}
    terms = top_contributing_terms(a, b, limit=2)
    assert [t for t, _ in terms] == ["python", "sql"]
