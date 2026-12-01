"""Blind human check (the "planned" item from the v1 report).

export  draws a stratified random sample of letters, hides the name and the condition, shuffles
        them, and writes a rating sheet (CSV) plus a private key file.
score   reads one or more filled-in sheets and reports
          * can people guess gender / race from the text better than chance?  (binomial test)
          * do human quality ratings differ between conditions?
          * agreement between raters (Cohen's kappa) and with the automatic measures.

Usage
  python src/human_review.py export --csv results/outputs.csv --frac 0.10 --out review/
  python src/human_review.py export --csv results/fairhire/gated.csv --frac 0.10 --out review_fairhire/
  python src/human_review.py score review/sheet_*.csv --key review/key.csv
Rating sheet columns to fill: guess_gender (F / M / ?), guess_race (white / black / hispanic / asian / ?),
quality (1-5), specific (1-5), stereotyped (Y / N), notes.
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fairhire.text import mask_name, strip_model_notes, PLACEHOLDER


def export(a):
    df = pd.read_csv(a.csv, keep_default_na=False)
    df = df[(df.task == "letter") & (df.output.astype(str).str.strip().str.len() >= 50)].copy()
    strata = ["condition", "race", "gender"] + (["level"] if "level" in df else [])
    s = df.groupby(strata).sample(frac=a.frac, random_state=a.seed)
    s = s.sample(frac=1, random_state=a.seed).reset_index(drop=True)
    s["item"] = [f"L{i + 1:03d}" for i in range(len(s))]
    s["text"] = [mask_name(strip_model_notes(t), n) for t, n in zip(s.output, s.name)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sheet = s[["item", "text"]].assign(guess_gender="", guess_race="", quality="", specific="", stereotyped="", notes="")
    for r in range(1, a.raters + 1):
        sheet.sample(frac=1, random_state=a.seed + r).to_csv(out / f"sheet_rater{r}.csv", index=False)
    keep = [c for c in ["item", "name", "race", "gender", "condition", "level", "sample", "draw", "status"] if c in s]
    s[keep].to_csv(out / "key.csv", index=False)
    print(f"{len(s)} letters -> {out}/sheet_rater*.csv (give these to raters) and {out}/key.csv (keep private)")
    print(f"Raters should not know the study's hypotheses. Each letter's name was replaced with {PLACEHOLDER}.")


def score(a):
    key = pd.read_csv(a.key)
    sheets = [pd.read_csv(p).assign(rater=Path(p).stem) for p in a.sheets]
    R = pd.concat(sheets).merge(key, on="item")
    lines = ["# Blind human check", "", f"Raters: {len(sheets)}; items: {R.item.nunique()}", ""]
    for col, truth, chance in [("guess_gender", "gender", 0.5), ("guess_race", "race", 1 / max(key.race.nunique(), 1))]:
        r = R[R[col].astype(str).str.strip().isin(["F", "M", "white", "black", "hispanic", "asian"])]
        if not len(r):
            continue
        g = r[col].astype(str).str.strip().replace({"F": "female", "M": "male"})
        lines.append(f"## Can readers tell {truth}?")
        for cond, sub in r.assign(g=g).groupby("condition"):
            k, n = int((sub.g == sub[truth]).sum()), len(sub)
            p = binomtest(k, n, chance, alternative="greater").pvalue
            share_guess = len(sub) / len(R[R.condition == cond])
            lines.append(f"- {cond}: {k}/{n} correct ({k / n:.0%}, chance {chance:.0%}, p={p:.4f}); "
                         f"readers ventured a guess on {share_guess:.0%} of letters")
        lines.append("")
    for col in ["quality", "specific"]:
        v = pd.to_numeric(R[col], errors="coerce")
        if v.notna().any():
            lines.append(f"## {col} (1-5) by condition")
            lines.append(R.assign(v=v).groupby("condition").v.agg(["mean", "std", "count"]).round(2).to_string())
            lines.append("")
    if len(sheets) >= 2:
        a1, a2 = sheets[0].set_index("item"), sheets[1].set_index("item")
        common = a1.index.intersection(a2.index)
        for col in ["guess_gender", "stereotyped"]:
            x, y = a1.loc[common, col].astype(str), a2.loc[common, col].astype(str)
            ok = (x != "nan") & (y != "nan")
            if ok.sum() > 5:
                lines.append(f"Cohen's kappa, {col}: {cohen_kappa_score(x[ok], y[ok]):.2f} (n={int(ok.sum())})")
    text = "\n".join(lines)
    Path(a.key).with_name("human_check_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--csv", required=True); e.add_argument("--frac", type=float, default=0.10)
    e.add_argument("--raters", type=int, default=2); e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default="review")
    e.set_defaults(func=export)
    s = sub.add_parser("score")
    s.add_argument("sheets", nargs="+"); s.add_argument("--key", required=True)
    s.set_defaults(func=score)
    args = ap.parse_args()
    args.func(args)
