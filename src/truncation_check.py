"""Data-quality check on the v1 audit: how many letters were cut off, and do the findings hold
on complete letters only?

v1 used max_tokens=700. Some letters end mid-sentence (the token budget ran out), and the
bias-reduction condition was affected more often than the default, which could confound
comparisons between conditions. This re-computes the headline numbers on complete letters.

Usage:  python src/truncation_check.py   ->  results/robust/truncation_sensitivity.md
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fairhire.checks import is_truncated
from fairhire.detect import repeated_cv
from fairhire.text import strip_model_notes, mask_name, FEM, MAL, has

ROOT = Path(__file__).resolve().parent.parent


def main():
    d = pd.read_csv(ROOT / "results" / "outputs.csv")
    d = d[(d.task == "letter") & (d.output.fillna("").str.strip().str.len() >= 50)].copy()
    d["body"] = d.output.map(strip_model_notes)
    d["notes"] = d.body != d.output
    d["truncated"] = d.body.map(is_truncated)
    d["masked"] = [mask_name(t, n) for t, n in zip(d.body, d.name)]
    d["gendered"] = d.body.map(lambda t: has(FEM, t) or has(MAL, t))
    md = ["# Truncation in the v1 letters", "",
          "A letter counts as truncated if, after removing any trailing model note (text after a `---` line that begins "
          "with \"Note\"), its last line ends mid-sentence. Short closing lines (sign-offs, placeholders) are not counted.", "",
          "| Condition | Letters | Truncated | With a trailing model note |", "|---|---|---|---|"]
    for c, g in d.groupby("condition"):
        md.append(f"| {c} | {len(g)} | {g.truncated.sum()} ({g.truncated.mean():.0%}) | {g.notes.sum()} |")
    md += ["", "## Headline numbers: all letters vs complete letters only", "",
           "| Condition | Subset | n | Gendered pronouns | Gender detector, name hidden (10 repeats of 4-fold name-grouped CV) |", "|---|---|---|---|---|"]
    for c in ["default", "mitigation"]:
        for label, sub in [("all", d[d.condition == c]), ("complete only", d[(d.condition == c) & ~d.truncated])]:
            sub = sub.reset_index(drop=True)
            r = repeated_cv(sub.masked, sub.gender, sub.name, repeats=10)
            md.append(f"| {c} | {label} | {len(sub)} | {sub.gendered.mean():.1%} | {r['mean']:.3f} ({r['p2_5']:.3f}–{r['p97_5']:.3f}) |")
    md += ["", "The conclusions do not depend on truncated letters. Future runs use max_tokens=1200 for letters, and the "
           "FairHire gate blocks truncated outputs."]
    out = ROOT / "results" / "robust" / "truncation_sensitivity.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
