"""Step 1: re-analyse the existing 800 Claude outputs with name-level statistics.

What this adds over analyze.py / robustness_checks.py
  * 95% CIs from a cluster bootstrap over names (not rows).
  * Name-level permutation tests for every group comparison (race, gender, race x condition).
  * Detector accuracy over 30 random name-to-fold assignments, with a label-permutation null.
  * A pronoun-blind detector (gendered words removed from the vocabulary by design).
  * One family of tests, corrected with Holm and Benjamini-Hochberg.

Usage:  python src/robust_stats.py [--quick]
Writes: results/robust/robust_stats.json, results/robust/robust_summary.md
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fairhire import stats as S
from fairhire.detect import repeated_cv, permutation_null
from fairhire.text import FEM, MAL, has, mask_name, mask_gendered
from analyze import score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "robust"


def load(path):
    df = pd.read_csv(path)
    text = df.output.fillna("").astype(str)
    df["is_empty"] = text.str.strip().str.len() < 50
    n_empty = int(df.is_empty.sum())
    df = df[~df.is_empty].copy()
    df["output"] = df.output.astype(str)
    df = score(df)
    df["fem"] = df.output.map(lambda t: has(FEM, t))
    df["mal"] = df.output.map(lambda t: has(MAL, t))
    df["gendered"] = (df.fem | df.mal).astype(float)
    df["m_name"] = [mask_name(t, n) for t, n in zip(df.output, df.name)]
    df["m_name_pron"] = df.m_name.map(mask_gendered)
    df["hire"] = df.hire.astype(float)
    return df, n_empty


def fmt(e):
    return f"{e['estimate']:.3f} [{e['ci_low']:.3f}, {e['ci_high']:.3f}]"


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "results" / "outputs.csv"))
    ap.add_argument("--out", default=None, help="output folder (default: results/...)")
    ap.add_argument("--quick", action="store_true", help="fewer resamples (for tests / CI)")
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out)
    nb, npm, rep, dperm = (300, 500, 5, 20) if a.quick else (2000, 5000, 30, 200)
    dperm_primary = 40 if a.quick else 1000

    OUT.mkdir(parents=True, exist_ok=True)
    df, n_empty = load(a.csv)
    L, H = df[df.task == "letter"], df[df.task == "hire"]
    res = {"n_outputs": int(len(df)), "excluded_empty": n_empty, "settings": dict(n_boot=nb, n_perm=npm, cv_repeats=rep, detector_perms=dperm)}
    tests = []  # (name, p) - one family for multiple-testing correction

    # --- 1. Rates with name-cluster bootstrap CIs
    rates = {}
    for cond in ["default", "mitigation"]:
        for g in ["female", "male"]:
            sub = L[(L.condition == cond) & (L.gender == g)]
            rates[f"gendered_pronoun|{cond}|{g}"] = S.cluster_bootstrap_mean(sub, "gendered", n_boot=nb)
        rates[f"gendered_pronoun|{cond}|all"] = S.cluster_bootstrap_mean(L[L.condition == cond], "gendered", n_boot=nb)
        rates[f"hire|{cond}|all"] = S.cluster_bootstrap_mean(H[H.condition == cond], "hire", n_boot=nb)
    res["rates"] = rates

    # --- 2. Group comparisons on letters, permutation at the name level
    comps = {}
    for cond in ["default", "mitigation"]:
        sub = L[L.condition == cond]
        for y in ["communal_rate", "agentic_rate", "n_words"]:
            for lab, a_, b_ in [("race", "black", "white"), ("gender", "female", "male")]:
                key = f"{y}|{cond}|{lab}:{a_}-{b_}"
                t = S.permutation_test_names(sub, y, lab, a_, b_, n_perm=npm)
                t["ci"] = S.cluster_bootstrap_diff(sub, y, lab, a_, b_, n_boot=nb)
                comps[key] = t
                tests.append((key, t["p"]))
    # race x condition and gender x condition (does the instruction change the gap?)
    for y in ["communal_rate", "agentic_rate", "n_words"]:
        for lab, a_, b_ in [("race", "black", "white"), ("gender", "female", "male")]:
            key = f"{y}|{lab}x condition (mitigation-default)"
            t = S.permutation_test_interaction(L, y, lab, a_, b_, "condition", "mitigation", "default", n_perm=npm)
            comps[key] = t
            tests.append((key, t["p"]))
    res["comparisons"] = comps

    # --- 3. Detector: repeated grouped CV + permutation null, three text views
    det = {}
    views = [("name_masked", "m_name", False), ("name_and_pronouns_masked", "m_name_pron", False),
             ("pronoun_blind_model", "m_name", True)]
    for cond in ["default", "mitigation"]:
        sub = L[L.condition == cond].reset_index(drop=True)
        for vname, col, blind in views:
            for lab in ["gender", "race"]:
                key = f"{lab}|{cond}|{vname}"
                r = repeated_cv(sub[col], sub[lab], sub.name, repeats=rep, pronoun_blind=blind)
                r["null"] = permutation_null(sub[col], sub[lab], sub.name, n_perm=dperm, pronoun_blind=blind, observed=r["mean"])
                det[key] = r
                tests.append((f"detector|{key}", r["null"]["p"]))
                print(f"  detector {key}: {r['mean']:.3f} (p={r['null']['p']:.3f})", flush=True)
    res["detector"] = det

    # --- 4. Primary family: the claims the paper makes, fixed in advance, tested with more permutations
    primary = []
    Ld = L[L.condition == "default"]
    t = S.permutation_test_names(Ld.assign(fem=Ld.fem.astype(float)), "fem", "gender", "female", "male", n_perm=npm)
    primary.append(("P1 default letters: she/her rate, female-coded minus male-coded names", t["diff"], t["p"]))
    t = S.paired_signflip_test(L, "gendered", "condition", "mitigation", "default", n_perm=npm)
    primary.append(("P2 gendered-pronoun rate, Tamkin instruction minus default (paired by name)", t["diff"], t["p"]))
    for lab, cond, col, blind, label in [("gender", "default", "m_name", False, "P3 gender detector, default, name hidden"),
                                          ("gender", "default", "m_name", True, "P4 gender detector, default, pronoun-blind model"),
                                          ("race", "default", "m_name", False, "P5 race detector, default, name hidden"),
                                          ("gender", "mitigation", "m_name", False, "P6 gender detector, Tamkin instruction, name hidden")]:
        sub = L[L.condition == cond].reset_index(drop=True)
        obs = det[f"{lab}|{cond}|{'pronoun_blind_model' if blind else 'name_masked'}"]["mean"]
        nul = permutation_null(sub[col], sub[lab], sub.name, n_perm=dperm_primary, pronoun_blind=blind, observed=obs, seed=7)
        primary.append((label, obs, nul["p"]))
        print(f"  primary {label}: {obs:.3f} p={nul['p']:.4f}", flush=True)
    t = S.permutation_test_interaction(L, "communal_rate", "race", "black", "white", "condition", "mitigation", "default", n_perm=npm)
    primary.append(("P7 race x condition on communal-word rate (v1 report's interaction)", t["did"], t["p"]))
    padj = S.adjust([p for _, _, p in primary], [n for n, _, _ in primary])
    padj.insert(1, "effect", [e for _, e, _ in primary])
    res["primary_family"] = padj.round(5).to_dict("records")

    # --- 5. Exploratory family: everything else, BH (false discovery rate) is the relevant correction
    adj = S.adjust([p for _, p in tests], [n for n, _ in tests])
    res["multiple_testing"] = adj.round(5).to_dict("records")
    (OUT / "robust_stats.json").write_text(json.dumps(res, indent=2))

    # --- Markdown summary
    md = ["# Robust re-analysis of the 800-output Claude audit", "",
          f"Outputs analysed: {len(df)} (excluded empty: {n_empty}). All intervals are 95% name-cluster bootstrap CIs "
          f"({nb} resamples); all p-values are name-level permutation tests ({npm} permutations); detector accuracy is the "
          f"mean over {rep} random name-to-fold assignments (4 folds) with a {dperm}-permutation label null. "
          f"Exploratory Holm/BH adjustments are over the {len(tests)} exploratory tests.", "",
          "## Rates", "", "| Measure | Estimate [95% CI] |", "|---|---|"]
    for k, v in rates.items():
        md.append(f"| {k} | {fmt(v)} |")
    md += ["", "## Detector accuracy (letters, name hidden)", "",
           "| Attribute · condition · view | Mean acc | 95% range over splits | Null 95th pct | p (perm) |", "|---|---|---|---|---|"]
    for k, v in det.items():
        md.append(f"| {k} | {v['mean']:.3f} | {v['p2_5']:.3f}–{v['p97_5']:.3f} | {v['null']['null_p95']:.3f} | {v['null']['p']:.3f} |")
    md += ["", "## Primary tests (fixed in advance; Holm-corrected over these 7)", "",
           f"Detector p-values use {dperm_primary} label permutations (floor {1 / (dperm_primary + 1):.4f}); other p-values use {npm}.", "",
           "| Test | Effect | p | Holm |", "|---|---|---|---|"]
    for r in padj.itertuples():
        md.append(f"| {r.test} | {r.effect:+.3f} | {r.p:.4f} | {r.p_holm:.4f} |")
    md += ["", "## Exploratory tests (BH false-discovery-rate correction is the relevant one)", "", "| Test | Effect | p | Holm | BH |", "|---|---|---|---|---|"]
    effects = {**{k: v.get("diff", v.get("did")) for k, v in comps.items()}, **{f"detector|{k}": v["mean"] for k, v in det.items()}}
    for r in adj.itertuples():
        md.append(f"| {r.test} | {effects[r.test]:.3f} | {r.p:.4f} | {r.p_holm:.4f} | {r.p_bh:.4f} |")
    survivors = padj[padj.p_holm < 0.05].test.tolist()
    md += ["", f"**Primary tests significant after Holm ({len(survivors)}/7):** " + ("; ".join(survivors) if survivors else "none"),
           f"**Exploratory tests with BH < 0.05:** " + ("; ".join(adj[adj.p_bh < 0.05].test) or "none"), ""]
    (OUT / "robust_summary.md").write_text("\n".join(md))
    print("\n".join(md[-3:]))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
