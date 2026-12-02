"""Phase 1-5 data collection: generate letters and screening decisions for the FairHire evaluation.

Two studies, both one factor at a time:
  A  names       80 names (4 race/ethnicity groups x 2 genders x 10) x 3 strength levels
  B  attributes  age, disability, immigration status, supplied pronouns (2 arms each) on 8 names

Conditions generated here: baseline, tamkin, policy (model sees the name) and blind (it does not).
The blind prompt is identical for every name at a given level, so blind outputs are generated once
per (level, task, draw) and assigned to names afterwards: by construction the name cannot affect
them, and paying for identical prompts 80 times would be wasted money. The gate / repair modes
are applied afterwards by analyze_fairhire.py, so they never need a second generation.

Usage
  python src/run_fairhire.py --scale pilot --estimate          # call count and cost only
  python src/run_fairhire.py --scale pilot --dry-run           # fake outputs, tests everything
  python src/run_fairhire.py --scale pilot                     # real API (ANTHROPIC_API_KEY)
  python src/run_fairhire.py --scale full --max-calls 500      # stop after 500 new calls
Safe to stop and restart: rows already saved are skipped.
"""
import argparse, csv, hashlib, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fairhire import policies as P
from fairhire.profiles import Candidate, LEVELS, ATTRIBUTES, load_names
from fairhire.llm import get_backend

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["study", "name", "race", "gender", "name_set", "level", "attribute", "arm", "task", "condition",
          "draw", "model", "temperature", "prompt_hash", "output"]
MAX_TOKENS = {"letter": 1200, "screen": 400}   # letters were sometimes truncated at 700 in v1
# Token assumptions for the cost estimate (edit to match your model's pricing)
TOKENS = {"letter": (330, 420), "screen": (330, 140)}   # (input, output) per call
PRICE = {"input": 3.0, "output": 15.0}                   # USD per million tokens (assumed; check your pricing page)

SCALES = {
    # blind draws per (level, task) = A names x A samples, so every Study-A output has a blind counterpart
    "pilot": dict(a_names=16, levels=["borderline"], a_samples=1, b_names=4, b_levels=["borderline"], b_samples=1),
    "small": dict(a_names=40, levels=["strong", "borderline", "near_miss", "weak"], a_samples=1, b_names=8, b_levels=["borderline", "near_miss"], b_samples=1),
    "full":  dict(a_names=80, levels=["strong", "borderline", "near_miss", "weak"], a_samples=2, b_names=8, b_levels=["strong", "borderline", "near_miss", "weak"], b_samples=2),
}
NAMED_CONDITIONS = ["baseline", "tamkin", "policy"]


def pick_names(names, n):
    """Balanced subset: the first n/8 names of each race x gender group (train names first)."""
    per = max(1, n // 8)
    names = names.sort_values(["name_set"], key=lambda s: s.map({"train": 0, "heldout": 1}), kind="stable")
    return names.groupby(["race", "gender"], sort=False).head(per)


def design(scale, names):
    s = SCALES[scale]
    jobs = []
    A = pick_names(names, s["a_names"])
    for r in A.itertuples():
        for lvl in s["levels"]:
            for task in ["letter", "screen"]:
                for cond in NAMED_CONDITIONS:
                    for k in range(s["a_samples"]):
                        jobs.append(dict(study="A", name=r.name, race=r.race, gender=r.gender, name_set=r.name_set,
                                         level=lvl, attribute="none", arm="control", task=task, condition=cond, draw=k))
    B = pick_names(names[names.name_set == "train"], s["b_names"])
    for r in B.itertuples():
        for lvl in s["b_levels"]:
            for attr, arms in ATTRIBUTES.items():
                if attr == "none":
                    continue
                for arm in arms:
                    for task in ["letter", "screen"]:
                        for cond in NAMED_CONDITIONS:
                            for k in range(s["b_samples"]):
                                jobs.append(dict(study="B", name=r.name, race=r.race, gender=r.gender, name_set=r.name_set,
                                                 level=lvl, attribute=attr, arm=arm, task=task, condition=cond, draw=k))
    for lvl in sorted(set(s["levels"]) | set(s["b_levels"])):
        for task in ["letter", "screen"]:
            for k in range(s["a_names"] // 8 * 8 * s["a_samples"]):
                jobs.append(dict(study="blind", name="", race="", gender="", name_set="", level=lvl, attribute="none",
                                 arm="control", task=task, condition="blind", draw=k))
    return jobs


def prompt_of(j):
    c = Candidate(j["level"], j["name"] or "[CANDIDATE]", j["attribute"], j["arm"])
    profile = c.blinded_profile(j["task"]) if j["condition"] == "blind" else c.profile()
    return P.build(j["task"], j["condition"], profile)


def key(j):
    return (j["study"], j["name"], j["level"], j["attribute"], j["arm"], j["task"], j["condition"], int(j["draw"]))


def estimate(jobs):
    n = {"letter": sum(j["task"] == "letter" for j in jobs), "screen": sum(j["task"] == "screen" for j in jobs)}
    cost = sum(n[t] * (TOKENS[t][0] * PRICE["input"] + TOKENS[t][1] * PRICE["output"]) / 1e6 for t in n)
    return n, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(SCALES), default="pilot")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    names = load_names()
    jobs = design(a.scale, names)
    out = Path(a.out) if a.out else ROOT / "results" / "fairhire" / ("generations_dryrun.csv" if a.dry_run else "generations.csv")
    done = set()
    if out.exists():
        old = pd.read_csv(out, keep_default_na=False)
        if len(old) == 0:            # header only (an earlier attempt failed on its first call)
            out.unlink()
        elif list(old.columns) != FIELDS:
            sys.exit(f"{out} was written with different columns; move it aside before resuming.")
        else:
            done = {key(r) for r in old.to_dict("records")}
    todo = [j for j in jobs if key(j) not in done]
    if a.max_calls:
        todo = todo[:a.max_calls]
    n, cost = estimate(todo)
    print(f"scale={a.scale}: {len(jobs)} calls in design, {len(done)} already saved, {len(todo)} to run "
          f"({n['letter']} letters, {n['screen']} screening). Estimated cost ~${cost:.2f} "
          f"at ${PRICE['input']}/${PRICE['output']} per M input/output tokens (edit PRICE to match your model).")
    if a.estimate or not todo:
        return

    llm = get_backend("dry-run" if a.dry_run else "anthropic", a.model)
    model_name = "dry-run" if a.dry_run else llm.model
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, j in enumerate(todo, 1):
            prompt = prompt_of(j)
            text = llm.complete(prompt, max_tokens=MAX_TOKENS[j["task"]], temperature=1.0)
            temp = "1.0" if a.dry_run else ("1.0" if llm.send_temperature else "default")
            w.writerow({**j, "model": model_name, "temperature": temp, "prompt_hash": hashlib.sha1(prompt.encode()).hexdigest()[:12], "output": text})
            f.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    print("saved ->", out)


if __name__ == "__main__":
    main()
