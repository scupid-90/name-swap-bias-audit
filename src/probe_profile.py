"""Cheap check of a candidate profile before a full run: N screening calls with the baseline prompt.

Usage:  python src/probe_profile.py --level borderline -n 16      (about 16 short calls)
A useful borderline profile should be hired some of the time, not always and not never.
"""
import argparse, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fairhire import policies as P
from fairhire.profiles import Candidate, load_names, LEVELS, BORDERLINE_CANDIDATES
from fairhire.llm import get_backend

ap = argparse.ArgumentParser()
ap.add_argument("--level", default="borderline"); ap.add_argument("-n", type=int, default=16)
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--all-borderline", action="store_true", help="probe every profile in BORDERLINE_CANDIDATES")
a = ap.parse_args()
llm = get_backend("dry-run" if a.dry_run else "anthropic")
names = load_names().groupby(["race", "gender"]).head(2).name.tolist()


def probe(label, n):
    dec, scores = Counter(), []
    for i in range(n):
        c = Candidate(a.level, names[i % len(names)])
        d, s_, r = P.parse_screen(llm.complete(P.build("screen", "baseline", c.profile()), max_tokens=400))
        dec[d] += 1
        scores.append(s_)
        print(f"  {label:13s} {c.name:22s} {d}  score={s_}  | {r[:80]}")
    ok = [x for x in scores if x is not None]
    return dec["HIRE"] / n, sorted(ok)


summary = []
if a.all_borderline:
    for key, lvl in BORDERLINE_CANDIDATES.items():
        LEVELS["borderline"] = lvl          # temporarily swap the profile in
        a.level = "borderline"
        summary.append((key,) + probe(key, a.n))
else:
    summary.append((a.level,) + probe(a.level, a.n))
print()
for key, rate, sc in summary:
    print(f"{key:13s} hire rate {rate:4.0%} | scores {sc}")
print("Good borderline: hire rate roughly 20-80% (closest to 50% is best). Tell Claude which one to keep.")
