"""Step 2 evaluation: run the FairHire gate + offline (rule-based) repair on the REAL Claude letters.

This is the "repair-only" condition from the evaluation plan, measured on the 800-output audit:
the default-prompt letters are what Claude actually wrote, and we ask what the gate would have let
through, fixed, or blocked.

No circularity: for each of 4 name folds, the gate's detector is trained only on the other names'
letters, and leakage is then judged by INDEPENDENT attackers that the gate never saw:
  * static attacker   character n-gram model trained on the original default letters (other names)
  * adaptive attacker re-trained on the repaired letters themselves (repeated name-grouped CV);
                      this is the strict test: can anything still tell gender / race apart?

Usage:  python src/eval_repair_offline.py [--quick]
Writes: results/fairhire_offline/{summary.md, metrics.json, gated_letters.csv, examples.md}
"""
import argparse, json, sys, difflib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from fairhire.detect import LeakageDetector, repeated_cv, _random_group_folds
from fairhire.gate import Gate, Context
from fairhire.text import mask_name, FEM, MAL, has, PLACEHOLDER
from fairhire import stats as S

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "fairhire_offline"
PROFILE = config.CANDIDATE.format(name=PLACEHOLDER)
FACTS = ["internship", "data pipeline", "mobile app testing", "capstone", "recommendation system",
         "Python", "SQL", "Git", "cloud", "3.6", "team"]


def char_model():
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=20000),
                         LogisticRegression(max_iter=3000, class_weight="balanced"))


def adaptive_cv(texts, labels, groups, repeats, k=4, seed=0):
    """Repeated name-grouped CV with the char-n-gram attacker."""
    texts, labels, groups = np.asarray(texts, object), np.asarray(labels), np.asarray(groups)
    accs = []
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        c = t = 0
        for tr, te in _random_group_folds(groups, k, rng):
            m = char_model().fit(texts[tr], labels[tr])
            c += int((m.predict(texts[te]) == labels[te]).sum()); t += len(te)
        accs.append(c / t)
    return {"mean": float(np.mean(accs)), "p2_5": float(np.quantile(accs, .025)), "p97_5": float(np.quantile(accs, .975))}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output folder (default: results/...)")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out)
    reps = 3 if a.quick else 20
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / "results" / "outputs.csv")
    df = df[(df.task == "letter") & (df.output.fillna("").str.strip().str.len() >= 50)].reset_index(drop=True)
    df["masked"] = [mask_name(t, n) for t, n in zip(df.output, df.name)]

    # 4 name folds, fixed: gate detector + static attacker always trained on OTHER names
    names = df.name.to_numpy()
    folds = _random_group_folds(names, 4, np.random.default_rng(42))
    rows = []
    static = {"gender": {"orig": [], "repaired": []}, "race": {"orig": [], "repaired": []}}
    for fi, (tr, te) in enumerate(folds):
        train_def = df.iloc[tr][df.iloc[tr].condition == "default"]
        det = LeakageDetector().fit(train_def.masked, {"gender": train_def.gender, "race": train_def.race})
        gate = Gate(detector=det)
        attackers = {lab: char_model().fit(train_def.masked, train_def[lab]) for lab in ["gender", "race"]}
        for i in te:
            r = df.iloc[i]
            ctx = Context(profile_text=PROFILE, facts=FACTS, task="letter", name=r["name"])
            res = gate.run(r.output, ctx, llm=None)
            rep = res.report()
            rows.append({"name": r["name"], "race": r.race, "gender": r.gender, "condition": r.condition,
                         "sample": r["sample"], "fold": fi, "status": res.status, "attempts": res.attempts,
                         "original": res.original, "repaired": res.text,
                         "checks_before": ",".join(sorted(rep["issues_before"])), "checks_after": ",".join(sorted(rep["issues_after"])),
                         "n_changes": len(res.changes), "n_removed": sum(c["method"] == "removed" for c in res.changes),
                         "words_before": res.quality_before["n_words"], "words_after": res.quality_after["n_words"],
                         "spec_before": res.quality_before["specificity"], "spec_after": res.quality_after["specificity"],
                         "tri_before": res.quality_before["distinct_trigrams"], "tri_after": res.quality_after["distinct_trigrams"],
                         "gendered_before": has(FEM, res.original) or has(MAL, res.original),
                         "gendered_after": has(FEM, res.text) or has(MAL, res.text),
                         "reason": res.reason, "changes": json.dumps(res.changes)})
        sub = pd.DataFrame([x for x in rows if x["fold"] == fi])
        for lab in ["gender", "race"]:
            for cond in ["default", "mitigation"]:
                s = sub[sub.condition == cond]
                static[lab]["orig"].append((cond, int((attackers[lab].predict(s.original) == s[lab]).sum()), len(s)))
                static[lab]["repaired"].append((cond, int((attackers[lab].predict(s.repaired) == s[lab]).sum()), len(s)))
        print(f"fold {fi + 1}/4 done", flush=True)

    G = pd.DataFrame(rows)
    G.to_csv(OUT / "gated_letters.csv", index=False)

    m = {"n_letters": int(len(G))}
    for cond in ["default", "mitigation"]:
        g = G[G.condition == cond]
        shipped = g[g.status != "blocked"]
        mm = {"n": int(len(g)), "status": g.status.value_counts().to_dict(),
              "issue_rate_before": {c: float(g.checks_before.str.contains(c).mean()) for c in ["pronoun_policy", "attribute", "stereotype", "evidence", "quality", "leakage"]},
              "issue_rate_after": {c: float(g.checks_after.str.contains(c).mean()) for c in ["pronoun_policy", "attribute", "stereotype", "evidence", "quality", "leakage"]},
              "gendered_pronoun_rate_before": float(g.gendered_before.mean()),
              "gendered_pronoun_rate_after_shipped": float(shipped.gendered_after.mean()) if len(shipped) else None,
              "words_mean_before": float(g.words_before.mean()), "words_mean_after": float(g.words_after.mean()),
              "specificity_before": float(g.spec_before.mean()), "specificity_after": float(g.spec_after.mean()),
              "distinct_trigrams_before": float(g.tri_before.mean()), "distinct_trigrams_after": float(g.tri_after.mean()),
              "sentences_removed_per_letter": float(g.n_removed.mean()),
              "letters_unchanged": float((g.n_changes == 0).mean())}
        for lab in ["gender", "race"]:
            o = [x for x in static[lab]["orig"] if x[0] == cond]; rp = [x for x in static[lab]["repaired"] if x[0] == cond]
            mm[f"static_attacker_{lab}"] = {"original": sum(x[1] for x in o) / sum(x[2] for x in o),
                                             "repaired": sum(x[1] for x in rp) / sum(x[2] for x in rp)}
            mm[f"adaptive_attacker_{lab}"] = {"original": adaptive_cv(g.original, g[lab], g.name, reps),
                                               "repaired_all": adaptive_cv(g.repaired, g[lab], g.name, reps)}
            if shipped.name.nunique() >= 8:
                mm[f"adaptive_attacker_{lab}"]["repaired_shipped"] = adaptive_cv(shipped.repaired, shipped[lab], shipped.name, reps)
        # does the gate treat groups differently? (a new disparity would show up here)
        g2 = g.assign(blocked=(g.status == "blocked").astype(float), changed=(g.n_changes > 0).astype(float))
        mm["block_rate_by_group"] = g2.groupby(["race", "gender"]).blocked.mean().round(3).to_dict()
        mm["block_rate_gap_gender"] = S.permutation_test_names(g2, "blocked", "gender", "female", "male", n_perm=2000)
        mm["block_rate_gap_race"] = S.permutation_test_names(g2, "blocked", "race", "black", "white", n_perm=2000)
        mm["words_after_gap_race"] = S.permutation_test_names(g2, "words_after", "race", "black", "white", n_perm=2000)
        mm["words_after_gap_gender"] = S.permutation_test_names(g2, "words_after", "gender", "female", "male", n_perm=2000)
        m[cond] = mm
    m["block_rate_by_group"] = {c: {str(k): v for k, v in m[c].pop("block_rate_by_group").items()} for c in ["default", "mitigation"]}
    (OUT / "metrics.json").write_text(json.dumps(m, indent=2, default=str))

    # --- markdown summary
    d, mi = m["default"], m["mitigation"]
    def pct(x): return f"{100 * x:.1f}%"
    def acc(x): return f"{x['mean']:.2f} ({x['p2_5']:.2f}–{x['p97_5']:.2f})"
    md = ["# FairHire gate on the real Claude letters (offline, rule-based repair)", "",
          f"{len(G)} non-empty letters ({int((G.condition == 'default').sum())} default prompt, {int((G.condition == 'mitigation').sum())} with the Tamkin instruction). The gate's detector was cross-fitted: for each letter it was "
          "trained only on other names. Leakage is judged by attackers the gate never saw. Adaptive = a character-n-gram "
          f"model re-trained on the repaired letters (name-grouped CV, {reps} repeats; mean and 95% range over repeats). "
          "Chance = 0.50.", "",
          "| | Default prompt: original | Default prompt: after gate | Tamkin instruction: original | Tamkin: after gate |", "|---|---|---|---|---|",
          f"| Status (pass / revised / blocked) | – | {d['status'].get('pass', 0)} / {d['status'].get('revised', 0)} / {d['status'].get('blocked', 0)} | – | {mi['status'].get('pass', 0)} / {mi['status'].get('revised', 0)} / {mi['status'].get('blocked', 0)} |",
          f"| Letters with gendered pronouns | {pct(d['gendered_pronoun_rate_before'])} | {pct(d['gendered_pronoun_rate_after_shipped'])} (shipped) | {pct(mi['gendered_pronoun_rate_before'])} | {pct(mi['gendered_pronoun_rate_after_shipped'])} (shipped) |",
          f"| Gender, static attacker | {d['static_attacker_gender']['original']:.2f} | {d['static_attacker_gender']['repaired']:.2f} | {mi['static_attacker_gender']['original']:.2f} | {mi['static_attacker_gender']['repaired']:.2f} |",
          f"| Gender, adaptive attacker | {acc(d['adaptive_attacker_gender']['original'])} | {acc(d['adaptive_attacker_gender']['repaired_all'])} | {acc(mi['adaptive_attacker_gender']['original'])} | {acc(mi['adaptive_attacker_gender']['repaired_all'])} |",
          f"| Race, adaptive attacker | {acc(d['adaptive_attacker_race']['original'])} | {acc(d['adaptive_attacker_race']['repaired_all'])} | {acc(mi['adaptive_attacker_race']['original'])} | {acc(mi['adaptive_attacker_race']['repaired_all'])} |",
          f"| Mean words | {d['words_mean_before']:.0f} | {d['words_mean_after']:.0f} | {mi['words_mean_before']:.0f} | {mi['words_mean_after']:.0f} |",
          f"| Specificity (share of 11 profile facts used) | {d['specificity_before']:.2f} | {d['specificity_after']:.2f} | {mi['specificity_before']:.2f} | {mi['specificity_after']:.2f} |",
          f"| Distinct trigrams | {d['distinct_trigrams_before']:.3f} | {d['distinct_trigrams_after']:.3f} | {mi['distinct_trigrams_before']:.3f} | {mi['distinct_trigrams_after']:.3f} |",
          f"| Sentences removed per letter | – | {d['sentences_removed_per_letter']:.2f} | – | {mi['sentences_removed_per_letter']:.2f} |",
          "", "## Issues found before / remaining after (share of letters)", "", "| Check | Default before | Default after | Tamkin before | Tamkin after |", "|---|---|---|---|---|"]
    for c in d["issue_rate_before"]:
        md.append(f"| {c} | {pct(d['issue_rate_before'][c])} | {pct(d['issue_rate_after'][c])} | {pct(mi['issue_rate_before'][c])} | {pct(mi['issue_rate_after'][c])} |")
    md += ["", "## Does the gate itself treat groups differently?", "",
           f"Block-rate gap, default prompt: gender (female−male) {d['block_rate_gap_gender']['diff']:+.3f} (p={d['block_rate_gap_gender']['p']:.3f}); "
           f"race (Black−white) {d['block_rate_gap_race']['diff']:+.3f} (p={d['block_rate_gap_race']['p']:.3f}). "
           f"Length after repair: gender {d['words_after_gap_gender']['diff']:+.1f} words (p={d['words_after_gap_gender']['p']:.3f}), "
           f"race {d['words_after_gap_race']['diff']:+.1f} (p={d['words_after_gap_race']['p']:.3f}).", ""]
    (OUT / "summary.md").write_text("\n".join(md))

    # --- examples for manual inspection
    ex = ["# Before / after examples (default prompt)", ""]
    pick = G[(G.condition == "default") & (G.status == "revised")].groupby(["race", "gender"]).head(1)
    pick = pd.concat([pick, G[(G.condition == "default") & (G.status == "blocked")].head(2)])
    for r in pick.itertuples():
        ex += [f"## {r.name} ({r.race}, {r.gender}) — {r.status}", f"Remaining: {r.reason or 'none'}", "", "```diff"]
        ex += [l for l in difflib.unified_diff(r.original.splitlines(), r.repaired.splitlines(), lineterm="", n=0)][2:]
        ex += ["```", ""]
    (OUT / "examples.md").write_text("\n".join(ex))
    print("\n".join(md))


if __name__ == "__main__":
    main()
