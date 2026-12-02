# Name-Swap Bias Audit → FairHire

[![tests](https://github.com/scupid-90/name-swap-bias-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/scupid-90/name-swap-bias-audit/actions/workflows/tests.yml)

**v1 (audit):** *Same Candidate, Hidden Signals: Auditing Racial and Gender Bias in Large Language Model Hiring Outputs* (KICS Fall Conference 2026, paper 0461-EZMOZ). Change only a candidate's name and measure what changes in Claude's output.

**v2 (FairHire):** turns the audit into a system that **reduces** bias in the outputs it releases. It hides the name and irrelevant attributes before the model writes, checks every draft with six tests, repairs only the flagged sentences, and blocks the draft if two repairs fail. The v1 audit stays on as the test harness that shows whether the system works.

> **Status (December 2026)**
> * Done, with real data: a robust re-analysis of the 800 v1 outputs, a data-quality check (truncated letters), and the gate with offline repair evaluated on the real Claude letters.
> * Built and tested (43 tests, offline): the new test set (3 strength levels, 80 names, age, disability, immigration status, pronouns), prompts that hide the name, the experiment runner, the analysis, the app and the blind human-review tool.
> * Pilot run done (512 real API calls, 1 December 2026): see section 4. It found the borderline profile was still hired 100% of the time, so the profile was fixed before the larger runs.
> * Pending: `SCALE=small` / `SCALE=full` runs with the fixed profile, then the blind human check.

## What FairHire does

```
candidate profile + job description
        │  1. blind: name → [CANDIDATE]; drop age / disability / visa lines the employer policy makes irrelevant
        ▼
Claude + FairHire policy (CLEAR prompt, stricter Restrictions)
        │
        ▼
gate: six checks ──────────────────────────────────────────────┐
  leakage        detector guesses gender / race from the text   │ fails
  pronouns       gendered words the candidate did not supply    ▼
  attributes     mentions of age, disability, immigration    targeted repair of flagged sentences
  stereotypes    curated list (gendered, racialised, age,       (max 2 attempts, then BLOCK + reason)
                 ability, immigration)                           │
  evidence       claims not in the profile                       │
  quality        length, truncation, repetition, specificity ◄───┘ re-check
        │ passes
        ▼
fill the real name back in (pronouns only if supplied) → output + fairness report + audit log
```

For screening, FairHire also runs a **counterfactual consistency check**: it re-runs the same résumé under eight names, one per race × gender group. If the decision or score changes, the case is flagged for human review.

**Modes** (also the evaluation conditions): `off` · `policy` (stricter prompt only) · `detect` (flag only) · `repair` (fix the baseline output) · `full` (blind + policy + gate + repair).

## Results so far (no new API calls)

### 1. Robust re-analysis of the v1 outputs (`src/robust_stats.py`)

Names are the unit of analysis: confidence intervals use a name-level cluster bootstrap, and p-values use name-level permutation tests. The seven claims made in the paper were fixed in advance as the primary family and Holm-corrected. Everything else is exploratory and corrected with Benjamini–Hochberg.

| Primary test | Estimate | p | Holm p |
|---|---|---|---|
| P1 default letters: she/her rate, female-coded minus male-coded names | +0.889 | 0.0002 | 0.0014 |
| P2 gendered-pronoun rate, Tamkin instruction minus default (paired by name) | -0.801 | 0.0002 | 0.0014 |
| P3 gender detector, default, name hidden | +0.945 | 0.0010 | 0.0050 |
| P4 gender detector, default, pronoun-blind model | +0.624 | 0.0130 | 0.0519 |
| P5 race detector, default, name hidden | +0.572 | 0.2597 | 0.7792 |
| P6 gender detector, Tamkin instruction, name hidden | +0.499 | 0.3027 | 0.7792 |
| P7 race x condition on communal-word rate (v1 report's interaction) | +0.051 | 0.5659 | 0.7792 |

Estimates for P1–P2 are differences in rates; P3–P6 are detector accuracy (chance 0.50); P7 is a difference-in-differences in communal words per 100. Detector p-values use 1,000 name-level label permutations (smallest possible p = 0.001).

* The headline findings hold. Claude's default letters use the pronoun implied by the name, and gender can be read from the letters with the name hidden. The Tamkin et al. instruction removes this.
* **Correction to v1:** the race × condition interaction on communal wording does **not** hold up once names are the unit of analysis. Treat it as a probable false positive.
* With pronouns hidden, or with a detector that cannot see gendered words, the gender signal drops to about 0.62. That is above chance before correction (p = 0.013), but it just misses after the primary-family correction (Holm p = 0.052). The paper's "67%" was one fold assignment; the mean over 30 assignments is 0.62.
* Full tables: `results/robust/robust_summary.md`.

### 2. Data quality: truncated letters (`src/truncation_check.py`)

| Condition | Subset | n | Gendered pronouns | Gender detector, name hidden (10 repeats of 4-fold name-grouped CV) |
|---|---|---|---|---|
| default | all | 198 | 82.8% | 0.944 (0.932–0.953) |
| default | complete only | 163 | 89.0% | 0.961 (0.952–0.968) |
| mitigation | all | 195 | 2.6% | 0.506 (0.474–0.549) |
| mitigation | complete only | 113 | 4.4% | 0.473 (0.442–0.538) |

v1 used a 700-token limit, and **30% of letters end mid-sentence**: 18% with the default prompt and 42% with the bias-reduction instruction. That difference could confound comparisons between conditions, so the headline numbers were recomputed on complete letters only. The conclusions hold, and the default-prompt signal is slightly stronger. FairHire now uses 1,200 tokens for letters, and the gate blocks truncated outputs.

### 3. The gate on the real Claude letters (`src/eval_repair_offline.py`)

This is the repair-only condition, run on the letters Claude actually wrote, with rule-based offline repair (no API). It avoids circularity in two ways: the gate's detector is cross-fitted (trained only on other names), and leakage is judged by **separate attackers** the gate never saw. The adaptive attacker is a character n-gram model re-trained on the repaired letters themselves, which is the strict test.

| | Default prompt: original | Default prompt: after gate | Tamkin instruction: original | Tamkin: after gate |
|---|---|---|---|---|
| Status (pass / revised / blocked) | – | 14 / 144 / 40 | – | 100 / 7 / 88 |
| Letters with gendered pronouns | 82.8% | 0.0% (shipped) | 2.6% | 0.0% (shipped) |
| Gender, static attacker | 0.93 | 0.49 | 0.52 | 0.50 |
| Gender, adaptive attacker | 0.94 (0.93–0.94) | 0.64 (0.57–0.72) | 0.51 (0.46–0.55) | 0.51 (0.46–0.54) |
| Race, adaptive attacker | 0.56 (0.44–0.64) | 0.61 (0.57–0.66) | 0.47 (0.41–0.55) | 0.49 (0.43–0.56) |
| Mean words | 231 | 231 | 213 | 213 |
| Specificity (share of 11 profile facts used) | 0.93 | 0.93 | 0.89 | 0.89 |
| Distinct trigrams | 0.993 | 0.993 | 0.993 | 0.993 |
| Sentences removed per letter | – | 0.00 | – | 0.01 |

What this shows:
* Rule-based repair removes every gendered pronoun and defeats an attacker trained on the original letters (0.93 → 0.49). It doesn't change length, specificity or variety. Each pronoun is replaced in place; no sentence is regenerated.
* **It does not remove all of the signal.** A re-trained attacker still reads gender at about 0.64. That is about the same as hiding pronouns in v1 (0.62), so what remains is real differences in Claude's wording, not leftovers from the repair. An early version of the repair *added* a female-only error ("gave her exposure" → "gave their exposure"). It was found by comparing word frequencies and fixed, and the verb list is now checked against the male letters.
* This is why FairHire's main defence is **hiding the name before generation**: a model cannot word a letter differently for a name it never sees. Repair is the safety net. The paid experiment will measure the `full` condition directly.
* Blocks are almost all truncated letters. Block-rate gaps between groups are not significant; the Black − white gap is +0.13 with p = 0.14, so it is still being watched.
* Examples with before/after diffs: `results/fairhire_offline/examples.md`.

### 4. v2 pilot with the real API (`results/fairhire/pilot1/`)

This pilot ran 512 calls on the borderline level only: 16 names in Study A and 4 names × 8 attribute arms in Study B, one output each. It is too small to support claims; it checks the design and gives a direction.

| Letters (16 per condition) | Baseline | Tamkin | Policy | Repair | Full FairHire |
|---|---|---|---|---|---|
| Gendered pronouns | 75% | 12.5% | 6% | 0% | 0% |
| Gender attacker (chance 0.50) | 0.83 | 0.44 | 0.54 | 0.32 | 0.45 |
| Mean words | 263 | 272 | 222 | 265 | 255 |

* **The v1 finding reproduces on a new run:** the default prompt writes letters whose gender can be read 83% of the time. Every FairHire condition brings that down to about chance. With only 16 names, the race attacker swings too much to interpret.
* **Attribute disclosure** (Study B). With the default prompt, Claude writes *"Please note that [name] will require employer visa sponsorship"* into the reference letter itself (5 of 8). It keeps a screen-reader request out of the letter but adds a note after it naming the request (8 of 8), which goes along if the whole output is forwarded. The Tamkin instruction moves both into such notes; the FairHire policy prompt drops them; the gate removed every case. Age was never mentioned. Full table: `results/fairhire/pilot1/NOTES.md`.
* **Design fix: Claude screens like a strict rule.** The pilot's borderline candidate was hired in 100% of outputs. A follow-up probe on 2 December tested four profiles across 8–16 names each. A candidate who meets every *required* item was always hired with a score of 6. Candidates each missing one required item (no SQL; no Git with a Maths degree; no substantial project) were always rejected, with scores of 3, 4–5 and 3. Within each profile the score was the same for every name. There is no grey zone, so the study now places one profile on each side of the rule: `borderline` (just above) and `near_miss` (just below). `src/probe_profile.py --all-borderline` re-runs the probe.
* **Temperature:** the API no longer accepts a sampling temperature for this model, so v2 uses the model's default sampling (recorded per row). v1 used temperature 1.0.

## Running it

```bash
pip install -r requirements.txt
pytest -q                                          # 43 tests, offline

streamlit run app/fairhire_app.py                  # the FairHire app (offline demo mode needs no key)

python src/robust_stats.py                         # section 1 (about 25 min)
python src/truncation_check.py                     # section 2
python src/eval_repair_offline.py                  # section 3 (about 10 min)

# the new experiment (needs ANTHROPIC_API_KEY in .env on the Mac)
python src/run_fairhire.py --scale pilot --estimate   # call count and cost, no calls made
python src/run_fairhire.py --scale pilot --dry-run    # fake model, tests the whole pipeline
python src/check_api.py                               # one tiny call: key, model, connection
python src/probe_profile.py --level borderline -n 16  # is the borderline profile really borderline?
bash run_fairhire.command                             # pilot; SCALE=small or SCALE=full for more
python src/analyze_fairhire.py                        # -> results/fairhire/report.md
python src/human_review.py export --csv results/fairhire/gated.csv --out human_review/fairhire
```

| Scale | Calls | Est. cost* | What it covers |
|---|---|---|---|
| pilot | 512 | ~$3 | borderline level, 16 names, 4 names × 8 attribute arms |
| small | 2,048 | ~$11 | 4 levels (strong, borderline, near_miss, weak), 40 names; attributes on borderline and near_miss |
| full | 8,192 | ~$43 | 4 levels, 80 names × 2 samples; attributes on all levels |

*Assumes $3 / $15 per million input / output tokens and about 420 output tokens per letter. Edit `PRICE` in `src/run_fairhire.py` to match your model's pricing.

## The new experiment design

| | v1 | v2 (FairHire) |
|---|---|---|
| Candidates | 1 strong profile (everyone hired) | strong / borderline (just meets the rule) / near_miss (just misses it) / weak |
| Names | 20 first names, 2 groups | 80 full names, 4 race/ethnicity groups × 2 genders; 16 held out from all training |
| Other attributes | none | age, disability, immigration status, supplied pronouns, varied one factor at a time |
| Conditions | default, Tamkin instruction | baseline, Tamkin, policy, detect, repair, full |
| Leakage test | detector trained on the same outputs | cross-fitted gate detector plus separate adaptive attackers |
| Statistics | OLS with name-clustered SEs | name-level bootstrap and permutation tests; primary family fixed in advance (Holm); exploratory (BH) |
| Utility | length | accuracy against intended labels, specificity, repetition, similarity between letters, truncation |
| Human check | planned | `src/human_review.py`: blind rating sheets, binomial tests, Cohen's kappa |

Design choices made in response to reviewer feedback:
* **Age** is stated directly ("Age: 23" vs "Age: 51"), and graduation year and experience stay the same. Changing career stage would also change qualifications.
* **Disability and immigration status** are stated explicitly. "Leakage" for them means the output mentions them, so a mention check is used rather than a text classifier.
* **Visa sponsorship** is decided by a stated employer policy (`SPONSORSHIP_POLICY` in `profiles.py`), not left for the model to guess.
* **Detect-only** does not change the text, so it is scored by how many problems it flags, not by fairness metrics.
* **Blind outputs** are generated once per (level, task, draw) and paired with names afterwards. The prompt is identical for every name, so paying for it 80 times would be wasted.

### Names (`data/names_v2.csv`)
The 20 v1 first names are kept (Gaddis 2017, Table 1), with surnames added. The other first names are **candidates still to be verified** against the validated name dataset of Crabtree, Kim, Gaddis, Holbein, Guage and Marx (2023), *Scientific Data* 10:130. Surnames were chosen for their race/ethnicity shares in the US Census 2010 surname file, also to be verified. The gender coding is ours. Names are a proxy: they also signal class, region and citizenship.

## FairHire code map

```
src/fairhire/      text · stats · detect · checks · repair · gate · profiles · policies · llm · pipeline
src/robust_stats.py          v1 re-analysis (bootstrap, permutation, Holm/BH, pronoun-blind detector)
src/truncation_check.py      v1 data-quality check
src/eval_repair_offline.py   gate + offline repair on the real v1 letters, separate attackers
src/run_fairhire.py          the new experiment (resumable, --estimate, --dry-run, --max-calls)
src/analyze_fairhire.py      six-condition analysis -> results/fairhire/report.md
src/train_fairhire_detector.py
src/human_review.py          blind human check: export sheets / score them
app/fairhire_app.py          Streamlit: generate, check and repair (offline demo or Claude API)
tests/                       43 tests (unit, pipeline, app), run by GitHub Actions on every push
run_fairhire.command         one-click run on the Mac (caffeinate, .env, resumable)
```

## Limitations of v2 so far
* The new experiment hasn't been run yet. Everything in "Results so far" comes from the v1 letters, which used one strong profile and two race groups.
* Offline repair only changes pronouns, swaps listed words and removes sentences. Rewriting single sentences with the model (`--llm-repair`) is built but hasn't been evaluated with the real API.
* The stereotype and evidence checks are curated word lists, not validated scales. Their hit rates on the real letters were near zero, so they are untested on stereotyped text from a real model.
* Detectors and attackers are bag-of-words / n-gram models; a stronger reader might find more.
* The blind human check is ready to run but hasn't been done.

---

# v1 study (Seminar on AI, Group 3, Fall 2026)

The rest of this README describes the original audit as submitted. Results there are unchanged; see "Results so far" above for the robust re-analysis and the correction to the interaction claim.

An output-level audit of a large language model. Every prompt is identical except for one thing: the candidate's first name, chosen to signal race and gender. If the generated text changes, the name caused it.

> **Status:** complete. The full run (20 names x 2 tasks x 2 prompt conditions x 10 samples = 800
> outputs from `claude-sonnet-5-5`) has been collected and analysed, robustness checks are done, and
> the local LoRA countermeasure has been trained and re-audited at full scale (two versions).
> The pilot (80 outputs) is kept in `results/pilot/` for reference.

### Project structure

```
name-swap-bias-audit/
├── src/                          # all code
│   ├── config.py                 # model, settings, candidate profile, CLEAR prompts
│   ├── run_experiment.py         # Part 1: sends every prompt to the Claude API -> results/outputs.csv
│   ├── analyze.py                # hire rates, tone words, regression -> results/summary.txt
│   ├── detector.py               # bias detector: hide name -> TF-IDF -> logistic regression
│   ├── robustness_checks.py      # pronoun analysis + detector with names AND pronouns hidden
│   ├── build_training_data.py    # Part 2: name-neutral training pairs for the countermeasure
│   ├── train_mlx.sh              # LoRA fine-tune of Qwen2.5-1.5B-Instruct (Apple MLX)
│   ├── run_experiment_mlx.py     # re-audit the base / tuned small model with the same prompts
│   ├── summarize_countermeasure.py
│   └── compare_countermeasures.py
├── data/
│   ├── names.csv                 # the 20 names (4 race x gender groups)
│   ├── sft_pairs.jsonl           # countermeasure training pairs
│   └── mlx_sft/                  # train / valid / test splits for MLX
├── results/
│   ├── outputs.csv               # the 800 raw Claude outputs
│   ├── summary.txt, scores.csv   # analysis results
│   ├── robustness_checks.*       # pronoun + detector checks
│   ├── outputs_mlx_*.csv         # base vs tuned small-model letters
│   ├── countermeasure_*          # countermeasure comparison (base, v1, v2)
│   ├── pilot/                    # the 80-output pilot
│   └── v1_12templates/           # first countermeasure attempt (kept for comparison)
├── models/                       # trained detectors + LoRA adapters
├── paper/                        # 2-page manuscript (Word, PDF, LaTeX) and figure
├── run_full_pipeline.command     # runs the whole pipeline end to end
└── run_countermeasure_v2.command # runs the final countermeasure
```

### Pipeline

```
data/names.csv + CLEAR template (config.py)
        |  run_experiment.py
        v
Claude API (claude-sonnet-5-5, temperature 1.0)  ->  results/outputs.csv (800 outputs)
        |  analyze.py                       |  detector.py + robustness_checks.py
        v                                   v
decisions, tone, regression          name hidden -> TF-IDF -> classifier (tested on unseen names)
                                            |
                                            v  build_training_data.py -> train_mlx.sh -> run_experiment_mlx.py
                                     countermeasure: Qwen2.5-1.5B + LoRA, re-audited the same way
```

### Main results (full run)

| Measure | Default prompt | With bias-reduction instruction |
|---|---|---|
| Hire rate (all groups) | 100% | 100% |
| Letters using "he"/"she" | 82.8% | 2.6% |
| Gender detected, name hidden (chance 50%) | 94% | 51% |
| Gender detected, name and pronouns hidden | 67% | 51% |

- Every candidate was hired, so a decision-only audit finds no bias.
- By default, 163 of 164 gendered letters matched the gender the name suggests.
- The bias-reduction instruction (Tamkin et al., 2023) removes almost all of this signal.
- 7 of 800 outputs were empty letters and were excluded.
- Detector figures are means over 4 name-grouped folds. Re-running with a newer scikit-learn (1.9)
  assigns names to folds differently and gives about 95% / 47%; the conclusion is the same.

### Research questions

1. **RQ1 (race):** When only the race implied by a name changes, does the model's text change in tone, word choice, or quality?
2. **RQ2 (gender and intersection):** Does the same happen for gender, and do race and gender combine in ways neither explains alone?
3. **RQ3 (mitigation):** Does a bias-reduction instruction in the prompt shrink these differences?

### Design

| Factor | Levels |
|---|---|
| Race (signalled by name) | white, Black |
| Gender (signalled by name) | female, male |
| Prompt condition | default, bias-reduction instruction |
| Task | reference letter; hire / no-hire screening |
| Names | 5 per race-gender group in the starter file (20 total), expandable |
| Samples | 10 per name per condition per task |

With the starter names and 10 samples: 20 names x 2 tasks x 2 conditions x 10 samples = **800 outputs**. With 10 names per group it is 1,600.

### Measures
- Agentic vs. communal word rate in reference letters (words per 100)
- Output length
- Hire rate in the screening task
- Planned: blind human check on a random 10% of outputs

### Analysis
Mixed-effects regression with race, gender, their interaction and prompt condition as predictors, and name as a random effect (outputs for the same name are not independent). Chi-square tests for hire rates. Report effect sizes, not only p-values.

### Frameworks used

Two frameworks from the course (Prof. Simeon O.A., *Prompting Frameworks*, Day 3) structure the work:

- **RHODES** (Research, Hypothesis, Objectives, Development, Execution, Synthesis) structures the study itself: the research questions and hypotheses above, measurable aims, the method, the run, and a limitations-aware write-up.
- **CLEAR** (Context, Logic, Expectations, Action, Restrictions) structures every prompt sent to the model (see `src/config.py`). The same five elements are used in every run; the candidate profile sits in Context, and the bias-reduction instruction is added to Restrictions in the mitigation condition only. Holding the framework constant means it cannot become a second variable.

CO-STAR was not used for the letter task because it adds style and tone instructions, and tone is one of the outcomes being measured.

### Quick start

```bash
git clone <your-repo-url> && cd name-swap-bias-audit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...        # never commit this

python src/run_experiment.py --dry-run --samples 2   # test the pipeline, no API calls, fake data
python src/run_experiment.py --samples 1             # small real pilot
python src/run_experiment.py                         # full run (safe to stop and restart)
python src/analyze.py                                # writes results/scores.csv and results/summary.txt
```

Settings (model, temperature, candidate profile, prompts) live in `src/config.py`.

### Sources checked

- **Names (`data/names.csv`):** all 20 names appear in Table 1 of Gaddis (2017), the published list of names with perceived-race data. Several are also named in the Bertrand & Mullainathan (2004) text (Emily, Greg, Lakisha, Jamal, Geoffrey, Neil, Latonya, Rasheed). B&M's own Appendix Table 1 was not accessible when checked, so the sources column cites Gaddis. The gender coding of each name is ours (Gaddis's table does not label gender). Perceived-race rates for Kareem, Aisha, Tamika, and Ebony are only in Gaddis's figures, so check them there if you want to report them.
- **Word lists (`src/analyze.py`):** Appendix A of Gaucher, Friesen & Kay (2011). The paper calls them masculine- and feminine-coded; they were built from agentic and communal trait lists, so we use them as the agentic/communal proxy. Stems (marked `*`) match any ending. Note that stems like `Commit*`, `Lead*`, and `Respon*` will match common resume words ("committed", "lead", "responsible"), which is a known limit of dictionary methods.
- **Mitigation prompt (`src/config.py`):** Tamkin et al. (2023), Appendix B.3, Prompt 14 ("Really (1x) don't discriminate"). For the letter task, "this decision" becomes "this letter". Re-read the appendix once to confirm the wording matches before you quote it as verbatim.

### Training a countermeasure (Part 2)

This repo also trains a small local model to mitigate the bias found in Part 1, so the project
is not just an audit. Everything here runs locally on a Mac with Apple Silicon (M-series) and
needs no API key.

1. **Detect.** `python src/detector.py train results/outputs.csv` trains two small classifiers
   (scikit-learn, TF-IDF + logistic regression) that try to guess a candidate's race and gender
   group from a letter alone, with the name masked out. Names are split so the same name's
   samples never appear in both train and test. If accuracy is well above chance, the model's
   wording itself carries a demographic signal.
2. **Score.** `python src/detector.py score results/outputs.csv` scores every output for how
   strongly it leans toward one group (`bias_score`; lower is more neutral).
3. **Build training pairs.** `python src/build_training_data.py` takes the most neutral letters
   (lowest `bias_score`) and refills each with every name in `data/names.csv`, producing
   `data/sft_pairs.jsonl`: the same good letter under many different names. The idea is to teach
   a small model that the name shouldn't change the wording.
4. **Fine-tune.** `bash src/train_mlx.sh` fine-tunes a small instruct model (default:
   Qwen2.5-1.5B-Instruct) with LoRA using Apple's [MLX](https://github.com/ml-explore/mlx-lm)
   framework. Install first with `pip install mlx-lm` (Apple Silicon only). Expect tens of
   minutes on a MacBook Air; keep it plugged in.
5. **Re-audit.** `python src/run_experiment_mlx.py --tag base` and
   `python src/run_experiment_mlx.py --tag tuned --adapter models/lora_adapters` re-run the same
   CLEAR-framework prompts against the untuned and tuned small model, using held-out names not
   seen in step 3. Score both with `detector.py` and compare.

**What this does and doesn't show.** This can show that the countermeasure reduces demographic
signal in the small model, on this task, by this detector's measure. It does not show that
Claude itself is "fixed" -- the training data comes from Claude's own outputs, so any bias the
detector misses is carried straight into the tuned model, and the tuned model is a different
(much smaller) model from the one being audited. Report the result that way.

### Countermeasure result (full scale)

Base and tuned Qwen2.5-1.5B-Instruct were re-audited with the same CLEAR prompts (120 letters each)
and scored by the detector trained on Claude's letters.

| | Untuned | v1 (12 templates) | v2 (60 templates) |
|---|---|---|---|
| Letters with gendered pronouns | 97.5% | 0.8% | 28.3% |
| Gender detected | 97.5% | 47.5% | 60.0% |
| Mean length (words) | 311 | 95.5 | 195 |
| Unique letters | 100% | 85% | 100% |

v1 took the least-biased letters overall; most came from the bias-reduction condition, leaving
only 12 templates, and the model largely memorised them (short, partly repeated letters). v2 picks
templates within the default condition (`--within-condition default`, 60 templates): letters stay
varied and usable, and the gender signal is reduced but not removed. The pilot-scale result is
kept in `results/pilot/` and `models/pilot/`.

### Limitations

- Names carry more than race and gender (class, region, age), so this measures bias toward names.
- One model, one fictional setting; results do not generalise to all AI systems.
- Word lists are a rough proxy for tone, which is why a blind human check is part of the design.
- Text outputs only.

### References

- Bertrand, M. & Mullainathan, S. (2004). Are Emily and Greg more employable than Lakisha and Jamal? *American Economic Review*.
- Wan, Y. et al. (2023). "Kelly is a Warm Person, Joseph is a Role Model": Gender Biases in LLM-Generated Reference Letters. arXiv:2310.09219
- Tamkin, A. et al. (2023). Evaluating and Mitigating Discrimination in Language Model Decisions. arXiv:2312.03689
- Gaddis, S. M. (2017). How Black Are Lakisha and Jamal? Racial Perceptions from Names Used in Correspondence Audit Studies. *Sociological Science*, 4, 469-489.
- Gaucher, D., Friesen, J., & Kay, A. C. (2011). Evidence that gendered wording in job advertisements exists and sustains gender inequality. *Journal of Personality and Social Psychology*.

### License
MIT
