"""Text processing and TF-IDF, implemented from scratch (pure stdlib).

Pipeline: lowercase -> tokenise -> drop stopwords (English plus common
Roman Urdu filler words) -> unigrams + bigrams -> sublinear TF-IDF with
smoothed inverse document frequency -> L2-normalised sparse vectors
(plain dicts) -> cosine similarity.
"""

from __future__ import annotations

import math
import re
from collections import Counter

# English stopwords: high-frequency words that carry no matching signal.
ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    """
    a an the and or but if then else when while of at by for with about
    against between into through during before after above below to from
    up down in out on off over under again further once here there all
    any both each few more most other some such no nor not only own same
    so than too very can will just should now i me my we our you your he
    him his she her it its they them their what which who whom this that
    these those am is are was were be been being have has had having do
    does did doing would could shall may might must as per via etc
    """.split()
)

# Common Roman Urdu filler words. Pakistani resumes and job posts often
# mix Roman Urdu into English text ("mujhe Python aati hai", "kaam ka
# tajurba hai"); these words should not count as matching signal.
ROMAN_URDU_STOPWORDS: frozenset[str] = frozenset(
    """
    hai hain tha thi thay ho hun hoon mein main mujhe mera meri mere
    hum hamara aap apka aapka tum tumhara yeh ye woh wo is us iss uss
    ke ki ka ko se par per aur ya lekin magar kyunke kyunki agar to bhi
    nahi nahin na kar karke kiya kia gaya gayi karna chahiye wala wali
    walay liye sath saath bohat bahut boht zyada kam acha achi theek
    bilkul sirf abhi phir jab tab kahan kab kya kyun kaise kaisa kitna
    sab kuch koi kisi apna apni apne hamari tumhari unka inka unki inki
    raha rahi rahe hoga hogi honge sakta sakti sakte chahte chahta
    """.split()
)

STOPWORDS: frozenset[str] = ENGLISH_STOPWORDS | ROMAN_URDU_STOPWORDS

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+#.][a-z0-9]+)*[+#]*")


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase and split text into word tokens.

    Keeps skill-like tokens intact where possible (``c++``, ``c#``,
    ``node.js``). Single characters are dropped unless they are digits
    (``c`` alone is too ambiguous to be a useful token here; the skills
    extractor handles named skills separately).
    """
    if not text:
        return []
    tokens = _TOKEN_RE.findall(text.lower())
    cleaned: list[str] = []
    for token in tokens:
        token = token.strip(".")
        if not token:
            continue
        if len(token) == 1 and not token.isdigit():
            continue
        if remove_stopwords and token in STOPWORDS:
            continue
        cleaned.append(token)
    return cleaned


def ngrams(tokens: list[str], ngram_range: tuple[int, int] = (1, 2)) -> list[str]:
    """All n-grams for n in ``ngram_range`` (inclusive), as joined strings."""
    lo, hi = ngram_range
    if lo < 1 or hi < lo:
        raise ValueError("ngram_range must satisfy 1 <= lo <= hi")
    result: list[str] = []
    for n in range(lo, hi + 1):
        if n == 1:
            result.extend(tokens)
        else:
            result.extend(
                " ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)
            )
    return result


class TfidfVectorizer:
    """A small TF-IDF vectorizer over sparse dict vectors.

    - Term frequency: sublinear, ``1 + ln(tf)``.
    - Inverse document frequency: smoothed,
      ``ln((1 + N) / (1 + df)) + 1`` (never zero, never negative).
    - Vectors are L2-normalised, so cosine similarity is a dot product.
    """

    def __init__(self, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self.ngram_range = ngram_range
        self.vocabulary_: dict[str, int] = {}
        self.idf_: dict[str, float] = {}
        self.n_documents_: int = 0

    # -- internal -----------------------------------------------------
    def _terms(self, text: str) -> list[str]:
        return ngrams(tokenize(text), self.ngram_range)

    # -- public -------------------------------------------------------
    def fit(self, documents: list[str]) -> "TfidfVectorizer":
        if not documents:
            raise ValueError("cannot fit TF-IDF on an empty document list")
        doc_freq: Counter[str] = Counter()
        for doc in documents:
            doc_freq.update(set(self._terms(doc)))
        n = len(documents)
        self.n_documents_ = n
        self.vocabulary_ = {term: i for i, term in enumerate(sorted(doc_freq))}
        self.idf_ = {
            term: math.log((1 + n) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        return self

    def transform(self, text: str) -> dict[str, float]:
        """Vectorise one document. Unknown terms are ignored."""
        if not self.vocabulary_:
            raise ValueError("vectorizer is not fitted yet")
        counts = Counter(t for t in self._terms(text) if t in self.idf_)
        vector = {
            term: (1.0 + math.log(count)) * self.idf_[term]
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm == 0.0:
            return {}
        return {term: value / norm for term, value in vector.items()}

    def fit_transform(self, documents: list[str]) -> list[dict[str, float]]:
        self.fit(documents)
        return [self.transform(doc) for doc in documents]


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine similarity of two sparse vectors, clamped to [0, 1].

    Works for any vectors (normalises internally), returns 0.0 when
    either vector is empty.
    """
    if not a or not b:
        return 0.0
    # Iterate over the smaller dict for speed.
    if len(a) > len(b):
        a, b = b, a
    dot = sum(value * b.get(term, 0.0) for term, value in a.items())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def top_contributing_terms(
    a: dict[str, float], b: dict[str, float], limit: int = 8
) -> list[tuple[str, float]]:
    """Terms contributing most to the cosine similarity, best first.

    Contribution of a shared term is ``a[term] * b[term]`` on the
    normalised vectors. Ties break alphabetically for determinism.
    """
    contributions = [
        (term, value * b[term]) for term, value in a.items() if term in b
    ]
    contributions.sort(key=lambda item: (-item[1], item[0]))
    return contributions[:limit]
