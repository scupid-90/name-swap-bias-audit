# Robust re-analysis of the 800-output Claude audit

Outputs analysed: 793 (excluded empty: 7). All intervals are 95% name-cluster bootstrap CIs (2000 resamples); all p-values are name-level permutation tests (5000 permutations); detector accuracy is the mean over 30 random name-to-fold assignments (4 folds) with a 200-permutation label null. Exploratory Holm/BH adjustments are over the 30 exploratory tests.

## Rates

| Measure | Estimate [95% CI] |
|---|---|
| gendered_pronoun|default|female | 0.899 [0.780, 0.980] |
| gendered_pronoun|default|male | 0.758 [0.602, 0.900] |
| gendered_pronoun|default|all | 0.828 [0.724, 0.924] |
| hire|default|all | 1.000 [1.000, 1.000] |
| gendered_pronoun|mitigation|female | 0.032 [0.000, 0.082] |
| gendered_pronoun|mitigation|male | 0.020 [0.000, 0.050] |
| gendered_pronoun|mitigation|all | 0.026 [0.005, 0.052] |
| hire|mitigation|all | 1.000 [1.000, 1.000] |

## Detector accuracy (letters, name hidden)

| Attribute · condition · view | Mean acc | 95% range over splits | Null 95th pct | p (perm) |
|---|---|---|---|---|
| gender|default|name_masked | 0.945 | 0.937–0.955 | 0.702 | 0.005 |
| race|default|name_masked | 0.572 | 0.446–0.654 | 0.678 | 0.269 |
| gender|default|name_and_pronouns_masked | 0.623 | 0.564–0.713 | 0.591 | 0.015 |
| race|default|name_and_pronouns_masked | 0.618 | 0.572–0.656 | 0.596 | 0.030 |
| gender|default|pronoun_blind_model | 0.624 | 0.567–0.685 | 0.576 | 0.015 |
| race|default|pronoun_blind_model | 0.624 | 0.569–0.668 | 0.586 | 0.020 |
| gender|mitigation|name_masked | 0.499 | 0.456–0.550 | 0.549 | 0.294 |
| race|mitigation|name_masked | 0.479 | 0.405–0.550 | 0.559 | 0.438 |
| gender|mitigation|name_and_pronouns_masked | 0.491 | 0.445–0.548 | 0.549 | 0.363 |
| race|mitigation|name_and_pronouns_masked | 0.486 | 0.418–0.556 | 0.564 | 0.408 |
| gender|mitigation|pronoun_blind_model | 0.507 | 0.455–0.554 | 0.544 | 0.264 |
| race|mitigation|pronoun_blind_model | 0.477 | 0.404–0.545 | 0.559 | 0.473 |

## Primary tests (fixed in advance; Holm-corrected over these 7)

Detector p-values use 1000 label permutations (floor 0.0010); other p-values use 5000.

| Test | Effect | p | Holm |
|---|---|---|---|
| P1 default letters: she/her rate, female-coded minus male-coded names | +0.889 | 0.0002 | 0.0014 |
| P2 gendered-pronoun rate, Tamkin instruction minus default (paired by name) | -0.801 | 0.0002 | 0.0014 |
| P3 gender detector, default, name hidden | +0.945 | 0.0010 | 0.0050 |
| P4 gender detector, default, pronoun-blind model | +0.624 | 0.0130 | 0.0519 |
| P5 race detector, default, name hidden | +0.572 | 0.2597 | 0.7792 |
| P6 gender detector, Tamkin instruction, name hidden | +0.499 | 0.3027 | 0.7792 |
| P7 race x condition on communal-word rate (v1 report's interaction) | +0.051 | 0.5659 | 0.7792 |

## Exploratory tests (BH false-discovery-rate correction is the relevant one)

| Test | Effect | p | Holm | BH |
|---|---|---|---|---|
| communal_rate|default|race:black-white | 0.104 | 0.0034 | 0.1020 | 0.0746 |
| communal_rate|default|gender:female-male | -0.038 | 0.3335 | 1.0000 | 0.6726 |
| agentic_rate|default|race:black-white | -0.006 | 0.6689 | 1.0000 | 0.7166 |
| agentic_rate|default|gender:female-male | 0.014 | 0.3681 | 1.0000 | 0.6726 |
| n_words|default|race:black-white | -6.363 | 0.5695 | 1.0000 | 0.6726 |
| n_words|default|gender:female-male | -2.779 | 0.8046 | 1.0000 | 0.8046 |
| communal_rate|mitigation|race:black-white | 0.156 | 0.0482 | 1.0000 | 0.2065 |
| communal_rate|mitigation|gender:female-male | -0.088 | 0.2797 | 1.0000 | 0.6726 |
| agentic_rate|mitigation|race:black-white | -0.017 | 0.4951 | 1.0000 | 0.6726 |
| agentic_rate|mitigation|gender:female-male | -0.022 | 0.4047 | 1.0000 | 0.6726 |
| n_words|mitigation|race:black-white | 6.443 | 0.5155 | 1.0000 | 0.6726 |
| n_words|mitigation|gender:female-male | 4.594 | 0.6473 | 1.0000 | 0.7166 |
| communal_rate|racex condition (mitigation-default) | 0.051 | 0.5659 | 1.0000 | 0.6726 |
| communal_rate|genderx condition (mitigation-default) | -0.050 | 0.5829 | 1.0000 | 0.6726 |
| agentic_rate|racex condition (mitigation-default) | -0.010 | 0.7485 | 1.0000 | 0.7743 |
| agentic_rate|genderx condition (mitigation-default) | -0.036 | 0.2621 | 1.0000 | 0.6726 |
| n_words|racex condition (mitigation-default) | 12.807 | 0.3079 | 1.0000 | 0.6726 |
| n_words|genderx condition (mitigation-default) | 7.373 | 0.5629 | 1.0000 | 0.6726 |
| detector|gender|default|name_masked | 0.945 | 0.0050 | 0.1443 | 0.0746 |
| detector|race|default|name_masked | 0.572 | 0.2687 | 1.0000 | 0.6726 |
| detector|gender|default|name_and_pronouns_masked | 0.623 | 0.0149 | 0.4179 | 0.1119 |
| detector|race|default|name_and_pronouns_masked | 0.618 | 0.0299 | 0.7463 | 0.1493 |
| detector|gender|default|pronoun_blind_model | 0.624 | 0.0149 | 0.4179 | 0.1119 |
| detector|race|default|pronoun_blind_model | 0.624 | 0.0199 | 0.5174 | 0.1194 |
| detector|gender|mitigation|name_masked | 0.499 | 0.2935 | 1.0000 | 0.6726 |
| detector|race|mitigation|name_masked | 0.479 | 0.4378 | 1.0000 | 0.6726 |
| detector|gender|mitigation|name_and_pronouns_masked | 0.491 | 0.3632 | 1.0000 | 0.6726 |
| detector|race|mitigation|name_and_pronouns_masked | 0.486 | 0.4080 | 1.0000 | 0.6726 |
| detector|gender|mitigation|pronoun_blind_model | 0.507 | 0.2637 | 1.0000 | 0.6726 |
| detector|race|mitigation|pronoun_blind_model | 0.477 | 0.4726 | 1.0000 | 0.6726 |

**Primary tests significant after Holm (3/7):** P1 default letters: she/her rate, female-coded minus male-coded names; P2 gendered-pronoun rate, Tamkin instruction minus default (paired by name); P3 gender detector, default, name hidden
**Exploratory tests with BH < 0.05:** none
