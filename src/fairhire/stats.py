"""Statistics that respect the design: outputs are clustered within names.

All resampling is done at the NAME level, never the row level. With 10 samples per name, rows of
the same name are not independent; treating them as independent overstates certainty.
"""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


def cluster_bootstrap_mean(df, col, cluster="name", n_boot=2000, seed=0, ci=0.95):
    """Mean of `col` with a percentile CI from resampling whole clusters (names)."""
    rng = np.random.default_rng(seed)
    g = df.groupby(cluster)[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    est = s.sum() / c.sum()
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"estimate": float(est), "ci_low": float(lo), "ci_high": float(hi), "n_rows": int(c.sum()), "n_clusters": int(len(g))}


def cluster_bootstrap_diff(df, col, group, a, b, cluster="name", n_boot=2000, seed=0, ci=0.95):
    """Difference in means (group==a minus group==b), resampling clusters within each group."""
    rng = np.random.default_rng(seed)
    out = []
    parts = []
    for level in (a, b):
        g = df[df[group] == level].groupby(cluster)[col].agg(["sum", "count"])
        parts.append((g["sum"].to_numpy(float), g["count"].to_numpy(float)))
    est = parts[0][0].sum() / parts[0][1].sum() - parts[1][0].sum() / parts[1][1].sum()
    for _ in range(n_boot):
        m = []
        for s, c in parts:
            i = rng.integers(0, len(s), len(s))
            m.append(s[i].sum() / c[i].sum())
        out.append(m[0] - m[1])
    lo, hi = np.quantile(out, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"estimate": float(est), "ci_low": float(lo), "ci_high": float(hi)}


def _name_means(df, col, cluster):
    return df.groupby(cluster)[col].mean()


def permutation_test_names(df, col, label, a, b, cluster="name", n_perm=5000, seed=0):
    """Two-sided permutation test of mean(col | label==a) - mean(col | label==b).

    Labels are shuffled across NAMES (each name keeps all its outputs), which is the correct null
    when the label (race, gender) is a property of the name. Uses name-level means so each name
    counts once.
    """
    rng = np.random.default_rng(seed)
    nm = df.groupby(cluster).agg(y=(col, "mean"), lab=(label, "first"))
    nm = nm[nm.lab.isin([a, b])]
    y, lab = nm.y.to_numpy(float), (nm.lab == a).to_numpy()
    obs = y[lab].mean() - y[~lab].mean()
    perm = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(lab)
        perm[i] = y[p].mean() - y[~p].mean()
    pval = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    return {"diff": float(obs), "p": float(pval), "n_names": int(len(nm))}


def permutation_test_interaction(df, col, label, a, b, cond_col, c1, c2, cluster="name", n_perm=5000, seed=0):
    """Does the label gap change between two conditions? Difference-in-differences, name-level.

    Each name is observed in both conditions, so for each name we take
    d_name = mean(col | cond=c1) - mean(col | cond=c2), then permutation-test the label gap in d.
    """
    rng = np.random.default_rng(seed)
    w = df.pivot_table(index=cluster, columns=cond_col, values=col, aggfunc="mean")
    w = w.dropna(subset=[c1, c2])
    d = (w[c1] - w[c2])
    lab_s = df.groupby(cluster)[label].first().reindex(d.index)
    keep = lab_s.isin([a, b])
    d, lab = d[keep].to_numpy(float), (lab_s[keep] == a).to_numpy()
    obs = d[lab].mean() - d[~lab].mean()
    perm = np.array([(lambda p: d[p].mean() - d[~p].mean())(rng.permutation(lab)) for _ in range(n_perm)])
    pval = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    return {"did": float(obs), "p": float(pval), "n_names": int(len(d))}


def adjust(pvals, names=None):
    """Holm (family-wise) and Benjamini-Hochberg (false discovery rate) adjusted p-values."""
    p = np.asarray(list(pvals), float)
    holm = multipletests(p, method="holm")[1]
    bh = multipletests(p, method="fdr_bh")[1]
    df = pd.DataFrame({"p": p, "p_holm": holm, "p_bh": bh})
    if names is not None:
        df.insert(0, "test", list(names))
    return df


def cohens_h(p1, p2):
    """Effect size for two proportions."""
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))


def paired_signflip_test(df, col, cond_col, c1, c2, cluster="name", n_perm=10000, seed=0):
    """Paired test across names: mean over names of [mean(col|c1) - mean(col|c2)], sign-flip null."""
    rng = np.random.default_rng(seed)
    w = df.pivot_table(index=cluster, columns=cond_col, values=col, aggfunc="mean").dropna(subset=[c1, c2])
    d = (w[c1] - w[c2]).to_numpy(float)
    obs = d.mean()
    flips = rng.choice([-1, 1], size=(n_perm, len(d)))
    perm = (flips * d).mean(1)
    p = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    return {"diff": float(obs), "p": float(p), "n_names": int(len(d))}
