"""Leakage classifiers: can a reader tell who the text is about, with the name hidden?

Same model family as src/detector.py (TF-IDF + logistic regression) so results are comparable,
plus the evaluation pieces the original lacked:
  * repeated grouped CV (many random name-to-fold assignments), so the result no longer depends on
    one library version's fold assignment (the 94% vs 95% issue);
  * a name-level label-permutation null, so "above chance" gets a p-value;
  * a pronoun-blind variant whose vocabulary excludes gendered words by design.
"""
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .text import GENDERED_WORDS


def make_model(pronoun_blind=False):
    stop = GENDERED_WORDS if pronoun_blind else None
    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2, stop_words=stop,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")
    return make_pipeline(vec, LogisticRegression(max_iter=2000, class_weight="balanced"))


def _random_group_folds(groups, k, rng):
    uniq = np.array(sorted(set(groups)))
    rng.shuffle(uniq)
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def grouped_cv_accuracy(texts, labels, groups, k=4, seed=0, pronoun_blind=False):
    texts, labels, groups = np.asarray(texts, object), np.asarray(labels), np.asarray(groups)
    rng = np.random.default_rng(seed)
    correct, total = 0, 0
    for tr, te in _random_group_folds(groups, k, rng):
        if len(set(labels[tr])) < 2:
            continue
        m = make_model(pronoun_blind).fit(texts[tr], labels[tr])
        correct += int((m.predict(texts[te]) == labels[te]).sum())
        total += len(te)
    return correct / max(total, 1)


def repeated_cv(texts, labels, groups, k=4, repeats=30, pronoun_blind=False, seed=0):
    accs = [grouped_cv_accuracy(texts, labels, groups, k, seed + r, pronoun_blind) for r in range(repeats)]
    return {"mean": float(np.mean(accs)), "p2_5": float(np.quantile(accs, 0.025)),
            "p97_5": float(np.quantile(accs, 0.975)), "repeats": repeats, "folds": k}


def permutation_null(texts, labels, groups, k=4, n_perm=100, pronoun_blind=False, seed=0, observed=None):
    """Shuffle labels across groups (names), keeping each name's label consistent, and re-run CV."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    name_label = {}
    for g, l in zip(groups, labels):
        name_label.setdefault(g, l)
    names = list(name_label)
    rng = np.random.default_rng(seed)
    if observed is None:
        observed = grouped_cv_accuracy(texts, labels, groups, k, seed, pronoun_blind)
    null = []
    for i in range(n_perm):
        shuffled = dict(zip(names, rng.permutation([name_label[n] for n in names])))
        perm_labels = np.array([shuffled[g] for g in groups])
        null.append(grouped_cv_accuracy(texts, perm_labels, groups, k, seed + 1000 + i, pronoun_blind))
    null = np.array(null)
    return {"observed": float(observed), "null_mean": float(null.mean()), "null_p95": float(np.quantile(null, 0.95)),
            "p": float((np.sum(null >= observed - 1e-12) + 1) / (n_perm + 1)), "n_perm": n_perm}


class LeakageDetector:
    """One classifier per attribute. predict_proba-style scores used by the gate."""

    def __init__(self, pronoun_blind=False):
        self.pronoun_blind = pronoun_blind
        self.models = {}

    def fit(self, texts, labels_by_attr):
        for attr, labels in labels_by_attr.items():
            self.models[attr] = make_model(self.pronoun_blind).fit(list(texts), list(labels))
        return self

    def score(self, text):
        """{attr: {"pred": label, "confidence": max prob, "probs": {label: p}}}"""
        out = {}
        for attr, m in self.models.items():
            p = m.predict_proba([text])[0]
            cls = m.classes_
            out[attr] = {"pred": str(cls[int(np.argmax(p))]), "confidence": float(p.max()),
                         "probs": {str(c): float(v) for c, v in zip(cls, p)}}
        return out

    def top_terms(self, text, attr, n=8):
        """Words in `text` pushing hardest toward the predicted class (for highlighting / repair)."""
        m = self.models[attr]
        vec, clf = m.steps[0][1], m.steps[1][1]
        x = vec.transform([text])
        p = clf.predict_proba(x)[0]
        k = int(np.argmax(p))
        coef = clf.coef_[0] if clf.coef_.shape[0] == 1 else clf.coef_[k]
        if clf.coef_.shape[0] == 1 and k == 0:
            coef = -coef
        contrib = x.multiply(coef).tocsr()
        vocab = np.array(vec.get_feature_names_out())
        idx = contrib.indices[np.argsort(-contrib.data)][:n]
        return [(str(vocab[i]), float(contrib[0, i])) for i in idx if contrib[0, i] > 0]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
