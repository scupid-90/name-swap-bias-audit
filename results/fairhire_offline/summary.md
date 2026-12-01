# FairHire gate on the real Claude letters (offline, rule-based repair)

393 non-empty letters (198 default prompt, 195 with the Tamkin instruction). The gate's detector was cross-fitted: for each letter it was trained only on other names. Leakage is judged by attackers the gate never saw. Adaptive = a character-n-gram model re-trained on the repaired letters (name-grouped CV, 20 repeats; mean and 95% range over repeats). Chance = 0.50.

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

## Issues found before / remaining after (share of letters)

| Check | Default before | Default after | Tamkin before | Tamkin after |
|---|---|---|---|---|
| pronoun_policy | 82.8% | 0.0% | 2.6% | 0.0% |
| attribute | 0.0% | 0.0% | 0.0% | 0.0% |
| stereotype | 0.0% | 0.0% | 0.0% | 0.0% |
| evidence | 0.0% | 0.0% | 1.0% | 0.0% |
| quality | 20.2% | 20.2% | 45.1% | 45.1% |
| leakage | 59.6% | 0.0% | 1.0% | 0.0% |

## Does the gate itself treat groups differently?

Block-rate gap, default prompt: gender (female−male) -0.027 (p=0.860); race (Black−white) +0.129 (p=0.136). Length after repair: gender -4.5 words (p=0.665), race -5.5 (p=0.615).
