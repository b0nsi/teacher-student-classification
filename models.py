"""The student (nearest category centre), its comparison models and the features they share.

The student: each document becomes one vector (up to 16 text pieces of 1,000 characters, spread from the start to the end, are embedded
and averaged; the document's most distinctive words are embedded and added). The average vector of the document's language is
subtracted, and every category is the unit mean of its training vectors. The highest cosine wins. The margin (top minus second cosine)
says how sure it is.
"""
import re
from collections import Counter

import numpy as np

from common import ADMIN, CATEGORIES, KEYWORDS, MAX_PIECES, SEED, detect_language, spread
from embed import PREFIX, unit

NAMES = CATEGORIES
OPENING, EXTRACT = 1500, 500
TOP_WORDS, MIN_DOCUMENTS, WORD_PATTERN = 30, 2, r"(?u)\b[^\W\d_]{3,}\b"


# ---- features --------------------------------------------------------------------------------------------------------

def view_segments(text: str) -> list:
    """The opening 1,500 characters and three 500-character extracts (the whole text when short): what the large model was shown."""
    if len(text) <= OPENING + 3 * EXTRACT:
        return [text]
    return [text[:OPENING]] + [text[len(text) * q // 4:len(text) * q // 4 + EXTRACT] for q in (1, 2, 3)]


def description_lines() -> list:
    from common import DEFINITIONS
    return [f"{name}: {about} (for example {example})" for name, about, example in DEFINITIONS]


def chunks(text: str) -> list:
    excerpt = text[:2800]
    return [PREFIX + excerpt[i:i + 1000] for i in range(0, len(excerpt), 1000)]


def prepare(docs, emb, max_pieces: int = MAX_PIECES) -> dict:
    """Embeddings of the text pieces (at most `max_pieces` per document), the large model's view and the category descriptions."""
    pieces = [emb.encode([PREFIX + p for p in spread(d.text, max_pieces)]) for d in docs]
    return {"pieces": pieces,
            "text_vec": [unit(rows.sum(axis=0)) for rows in pieces],
            "view_vec": [unit(emb.encode([PREFIX + s for s in view_segments(d.text)]).mean(axis=0)) for d in docs],
            "desc": emb.encode([PREFIX + t for t in description_lines()]),
            "langs": [detect_language(d.text) for d in docs]}


def top_words(docs, fit) -> dict:
    """{document id: its most distinctive words}. Word weights come from the `fit` documents only."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    from common import ITALIAN_WORDS
    stop = sorted(set(ENGLISH_STOP_WORDS) | set(ITALIAN_WORDS))
    vec = TfidfVectorizer(token_pattern=WORD_PATTERN, lowercase=True, stop_words=stop, sublinear_tf=True, min_df=MIN_DOCUMENTS)
    vec.fit([d.text for d in fit])
    matrix, vocab, out = vec.transform([d.text for d in docs]), vec.get_feature_names_out(), {}
    for i, d in enumerate(docs):
        row = matrix[i].toarray()[0]
        out[d.id] = " ".join(vocab[j] for j in np.argsort(-row, kind="stable")[:TOP_WORDS] if row[j] > 0)
    return out


# ---- scoring helpers -------------------------------------------------------------------------------------------------

def remove_language_mean(train, train_langs, test, test_langs):
    overall = train.mean(axis=0)
    means = {g: train[[x == g for x in train_langs]].mean(axis=0) for g in set(train_langs)}
    return (train - np.vstack([means[g] for g in train_langs]),
            test - np.vstack([means.get(g, overall) for g in test_langs]))


def _unit_rows(m):
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


def centre_scores(x, labels, langs, train, test):
    """(len(test), 6) cosines to the unit-length category centres, language mean removed."""
    a, b = remove_language_mean(x[train], [langs[i] for i in train], x[test], [langs[i] for i in test])
    a, b = _unit_rows(a), _unit_rows(b)
    out = np.full((len(test), len(NAMES)), -1.0)
    for j, name in enumerate(NAMES):
        rows = [k for k, i in enumerate(train) if labels[i] == name]
        if rows:
            out[:, j] = b @ _unit_rows(a[rows].mean(axis=0)[None, :])[0]
    return out


def margin_of(scores):
    top = np.sort(scores, axis=1)
    return top[:, -1] - top[:, -2]


def _logistic():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=10.0, class_weight="balanced", max_iter=2000, random_state=SEED)


def _log_probabilities(model, b):
    p = model.predict_proba(b)
    out = np.full((b.shape[0], len(NAMES)), -30.0)
    for col, c in enumerate(model.classes_):
        out[:, NAMES.index(str(c))] = np.log(np.clip(p[:, col], 1e-9, 1))
    return out


def _rows(pieces, i, extra):
    """The rows of one document and their weights: its pieces, plus its word vector (half the weight) when it has one."""
    block, kw = pieces[i], (None if extra is None else extra.get(i))
    if kw is None:
        return block, np.full(len(block), 1.0 / len(block)), False
    return np.vstack([block, kw[None, :]]), np.append(np.full(len(block), 0.5 / len(block)), 0.5), True


def piece_scores(pieces, labels, langs, train, test, extra=None):
    """Logistic regression trained on single text pieces; a document's score is the mean log-probability over its pieces."""
    parts_train = [_rows(pieces, i, extra) for i in train]
    x_train = np.vstack([p[0] for p in parts_train])
    y_train = [labels[i] for i, p in zip(train, parts_train) for _ in range(len(p[0]))]
    w_train = np.concatenate([p[1] for p in parts_train])
    g_train = [langs[i] for i, p in zip(train, parts_train) for _ in range(len(p[0]))]
    parts_test = [_rows(pieces, i, extra) for i in test]
    x_test = np.vstack([p[0] for p in parts_test])
    g_test = [langs[i] for i, p in zip(test, parts_test) for _ in range(len(p[0]))]
    a, b = remove_language_mean(x_train, g_train, x_test, g_test)
    model = _logistic().fit(a, y_train, sample_weight=w_train * len(w_train) / w_train.sum())
    p = model.predict_proba(b)
    column = [NAMES.index(str(c)) for c in model.classes_]
    out = np.full((len(test), len(NAMES)), -30.0)
    start = 0
    for k, (rows, _, has_words) in enumerate(parts_test):
        logs = np.log(np.clip(p[start:start + len(rows)], 1e-9, 1))
        start += len(rows)
        out[k, column] = 0.5 * logs[:-1].mean(axis=0) + 0.5 * logs[-1] if has_words else logs.mean(axis=0)
    return out


def with_description_cosines(rows, desc):
    rows = np.asarray(rows, dtype=float)
    return np.hstack([rows, _unit_rows(rows) @ _unit_rows(np.asarray(desc, dtype=float)).T])


# ---- the answers -----------------------------------------------------------------------------------------------------

def keyword_answer(text: str, fallback: str) -> str:
    """Hand-written word lists: the category whose words occur most often; no hit, the fallback."""
    counts = {}
    for w in re.findall(r"[^\W\d_]+", text, re.UNICODE):
        counts[w.lower()] = counts.get(w.lower(), 0) + 1
    scores = {name: sum(counts.get(w, 0) for w in set(words.split())) for name, words in KEYWORDS.items()}
    best = max(scores.values())
    return fallback if best == 0 else [n for n in NAMES if scores[n] == best][0]


def answer(docs, labels, feats, emb, train, test) -> dict:
    """Every model fitted on the documents `train` (indices) and answering the documents `test`.
    student        nearest category centre (the small model)
    logistic       logistic regression trained on single text pieces
    two_step       administration or not, then the other five categories
    logistic_plus  logistic regression with the large model's view and the category descriptions added, averaged with a
                   word-frequency model
    keywords       hand-written keyword lists
    commonest      the commonest training label
    Also the student's margin."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    n = len(docs)
    words = top_words(docs, [docs[i] for i in train])
    kw = {}
    for i in range(n):
        w = words.get(docs[i].id, "")
        kw[i] = unit(emb.encode(chunks(w)).mean(axis=0)) if w else None
    text_vec, pieces, view_vec, desc, langs = (feats[k] for k in ("text_vec", "pieces", "view_vec", "desc", "langs"))
    x = np.vstack([text_vec[i] if kw[i] is None else unit(text_vec[i] + kw[i]) for i in range(n)])
    y_train = [labels[i] for i in train]
    s1 = centre_scores(x, labels, langs, train, test)
    s2 = piece_scores(pieces, labels, langs, train, test, extra=kw)
    a, b = remove_language_mean(x[train], [langs[i] for i in train], x[test], [langs[i] for i in test])
    step1 = _logistic().fit(a, [t == ADMIN for t in y_train])
    rest = [k for k, t in enumerate(y_train) if t != ADMIN]
    step2 = _logistic().fit(a[rest], [y_train[k] for k in rest])
    p_admin = step1.predict_proba(b)[:, list(step1.classes_).index(True)]
    p_rest, names2 = step2.predict_proba(b), [str(c) for c in step2.classes_]
    c5 = [ADMIN if p_admin[k] >= 0.5 else names2[int(np.argmax(p_rest[k]))] for k in range(len(test))]
    x1 = np.vstack([unit(np.sum([text_vec[i], view_vec[i]] + ([] if kw[i] is None else [kw[i]]), axis=0)) for i in range(n)])
    x6 = with_description_cosines(x1, desc)
    a6, b6 = remove_language_mean(x6[train], [langs[i] for i in train], x6[test], [langs[i] for i in test])
    tfidf = TfidfVectorizer(min_df=2)
    word_model = _logistic().fit(tfidf.fit_transform([docs[i].text for i in train]), y_train)
    word_scores = _log_probabilities(word_model, tfidf.transform([docs[i].text for i in test]))
    c6 = (_log_probabilities(_logistic().fit(a6, y_train), b6) + word_scores) / 2
    counts = Counter(y_train)
    fallback = min(counts, key=lambda c: (-counts[c], c))  # the commonest label; a tie goes to the name that sorts first
    pick = lambda m: [NAMES[int(r.argmax())] for r in m]
    return {"student": pick(s1), "logistic": pick(s2), "two_step": c5, "logistic_plus": pick(c6),
            "keywords": [keyword_answer(docs[i].text, fallback) for i in test], "commonest": [fallback] * len(test),
            "margin": margin_of(s1)}
