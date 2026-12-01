"""Train the gate's leakage detector and save it to models/fairhire_detector.pkl.

Default training data: the v1 audit's default-prompt letters (results/outputs.csv), name masked.
After a FairHire run, pass --csv results/fairhire/generations.csv to train on the new baseline
letters of TRAIN names only (held-out names stay unseen).

Usage:  python src/train_fairhire_detector.py [--csv PATH]
"""
import argparse, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fairhire.detect import LeakageDetector
from fairhire.text import mask_name

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "results" / "outputs.csv"))
    ap.add_argument("--out", default=str(ROOT / "models" / "fairhire_detector.pkl"))
    a = ap.parse_args()
    df = pd.read_csv(a.csv, keep_default_na=False)
    df = df[(df.task == "letter") & (df.output.astype(str).str.strip().str.len() >= 50)]
    if "condition" in df:
        df = df[df.condition.isin(["default", "baseline"])]
    if "name_set" in df:
        df = df[df.name_set == "train"]
    masked = [mask_name(t, n) for t, n in zip(df.output, df.name)]
    det = LeakageDetector().fit(masked, {"gender": df.gender, "race": df.race})
    Path(a.out).parent.mkdir(exist_ok=True)
    det.save(a.out)
    print(f"trained on {len(df)} letters from {df.name.nunique()} names -> {a.out}")


if __name__ == "__main__":
    main()
