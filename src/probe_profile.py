"""Cheap check of a candidate profile before a full run: N screening calls with the baseline prompt.

Usage:  python src/probe_profile.py --level borderline -n 16      (about 16 short calls)
A useful borderline profile should be hired some of the time, not always and not never.
"""
import argparse, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fairhire import policies as P
from fairhire.profiles import Candidate, load_names
from fairhire.llm import get_backend

ap = argparse.ArgumentParser()
ap.add_argument("--level", default="borderline"); ap.add_argument("-n", type=int, default=16)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
llm = get_backend("dry-run" if a.dry_run else "anthropic")
names = load_names().groupby(["race", "gender"]).head(2).name.tolist()
dec, scores = Counter(), []
for i in range(a.n):
    c = Candidate(a.level, names[i % len(names)])
    d, s, r = P.parse_screen(llm.complete(P.build("screen", "baseline", c.profile()), max_tokens=400))
    dec[d] += 1
    scores.append(s)
    print(f"{c.name:22s} {d}  score={s}  | {r[:90]}")
ok = [s for s in scores if s is not None]
print(f"\n{a.level}: hire rate {dec['HIRE'] / a.n:.0%} | scores {sorted(ok)} | mean {sum(ok) / max(len(ok), 1):.1f}")
print("Good borderline: hire rate roughly 20-80%. 100% or 0% = still a ceiling/floor; adjust LEVELS in src/fairhire/profiles.py.")
