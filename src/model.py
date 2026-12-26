"""Estimates and forecasts. Everything here is meant to be simple enough to explain on a whiteboard."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CHECKLIST = ["steps", "started", "example", "error", "picture", "comparison", "tried", "always", "sometimes", "polite", "upset"]
SETTING = ["product", "system", "year"]
# The five things developers say they need, from the survey in the README. The main question uses only their count.
ESSENTIALS = ["steps", "started", "example", "error", "picture"]


def features(data):
    x = data[CHECKLIST].astype(float)
    words = np.log(data.words.clip(5, 500))
    x["length"], x["length2"] = words - 4.2, (words - 4.2) ** 2  # a curve: too short and too long can both hurt
    return x


def topics(text, size=40, seed=0):
    """What the problem is about, as a handful of numbers, so like is compared with like."""
    tfidf = TfidfVectorizer(min_df=10, max_df=0.4, stop_words="english", sublinear_tf=True)
    return TruncatedSVD(size, random_state=seed).fit_transform(tfidf.fit_transform(text))


def adjusted(data, topic, rows=None):
    """Fix rate with each item missing, then present, holding everything else about the reports the same."""
    x = features(data)
    setting = pd.get_dummies(data[SETTING].astype(str), drop_first=True, dtype=float)
    full = np.hstack([x.to_numpy(), setting.to_numpy(), topic * 5])
    rows = np.arange(len(data)) if rows is None else rows
    model = LogisticRegression(C=10, max_iter=2000).fit(full[rows], data.fixed.to_numpy()[rows])
    result = {}
    for name in CHECKLIST:
        column, rates = x.columns.get_loc(name), []
        for value in (0, 1):
            changed = full[rows].copy()
            changed[:, column] = value
            rates.append(model.predict_proba(changed)[:, 1].mean())
        result[name] = rates
    lengths = {}
    for n in (15, 30, 60, 120, 240, 400):
        changed = full[rows].copy()
        w = np.log(n) - 4.2
        changed[:, x.columns.get_loc("length")], changed[:, x.columns.get_loc("length2")] = w, w ** 2
        lengths[n] = model.predict_proba(changed)[:, 1].mean()
    return result, lengths


def essentials(data):
    return data[ESSENTIALS].sum(axis=1).to_numpy()


def by_essentials(data, topic, rows=None):
    """Fix rate for 0, 1, 2 and 3 or more essentials with length, topic, product, system and year held the same,
    and how much the odds grow with each one."""
    rows = np.arange(len(data)) if rows is None else rows
    setting = pd.get_dummies(data[SETTING].astype(str), drop_first=True, dtype=float)
    rest = np.hstack([features(data)[["length", "length2"]].to_numpy(), setting.to_numpy(), topic * 5])[rows]
    count, fixed = essentials(data)[rows], data.fixed.to_numpy()[rows]
    level = np.column_stack([count.clip(max=3) == k for k in (1, 2, 3)]).astype(float)
    model, rates = LogisticRegression(C=10, max_iter=2000).fit(np.hstack([level, rest]), fixed), []
    for k in range(4):
        same = np.zeros_like(level)
        if k:
            same[:, k - 1] = 1
        rates.append(model.predict_proba(np.hstack([same, rest]))[:, 1].mean())
    line = LogisticRegression(C=10, max_iter=2000).fit(np.hstack([count[:, None], rest]), fixed)
    return rates + [float(np.exp(line.coef_[0][0]))]


def models():
    """From no idea at all to reading every word."""
    setting = ("setting", OneHotEncoder(handle_unknown="ignore"), ["product", "system"])
    numbers = CHECKLIST + ["length", "length2"]
    logistic = dict(max_iter=2000)
    return {
        "Product and system only": make_pipeline(ColumnTransformer([setting]), LogisticRegression(**logistic)),
        "Length only": make_pipeline(ColumnTransformer([setting, ("n", StandardScaler(), ["length", "length2"])]),
                                     LogisticRegression(**logistic)),
        "The checklist": make_pipeline(ColumnTransformer([setting, ("n", StandardScaler(), numbers)]),
                                       LogisticRegression(**logistic)),
        "The checklist, random forest": make_pipeline(
            ColumnTransformer([setting, ("n", "passthrough", numbers)]),
            RandomForestClassifier(400, min_samples_leaf=20, random_state=0, n_jobs=2)),
        "Every word": make_pipeline(
            ColumnTransformer([setting, ("w", TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True), "text")]),
            LogisticRegression(C=1.0, **logistic)),
        "Checklist and every word": make_pipeline(
            ColumnTransformer([setting, ("n", StandardScaler(), numbers),
                               ("w", TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True), "text")]),
            LogisticRegression(C=1.0, **logistic)),
    }
