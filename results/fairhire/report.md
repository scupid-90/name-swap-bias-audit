# FairHire evaluation report

Source: `/Users/leon/Documents/FALL_26_SENIOR/seminoronAI/name-swap-bias-audit/results/fairhire/generations.csv`. Study A letters per condition: 16.

## Letters (Study A: names only, three strength levels)

| Condition | Blocked | Gendered pronouns | Gender attacker (chance .50) | Race attacker (chance .25) | Words | Specificity | Similarity between letters |
|---|---|---|---|---|---|---|---|
| baseline | 0.000 | 0.750 | 0.83 (0.76–0.88) | 0.34 (0.26–0.38) | 263 | 1.00 | 0.567 |
| tamkin | 0.000 | 0.125 | 0.44 (0.38–0.55) | 0.14 (0.00–0.25) | 272 | 1.00 | 0.654 |
| policy | 0.000 | 0.062 | 0.54 (0.38–0.74) | 0.42 (0.33–0.50) | 222 | 0.99 | 0.623 |
| detect | 0.000 | 0.750 | 0.83 (0.76–0.88) | 0.34 (0.26–0.38) | 263 | 1.00 | 0.567 |
| repair | 0.000 | 0.000 | 0.32 (0.12–0.53) | 0.49 (0.28–0.66) | 265 | 1.00 | 0.678 |
| full | 0.062 | 0.000 | 0.45 (0.30–0.60) | 0.11 (0.01–0.20) | 255 | 1.00 | 0.748 |

Detect = the baseline letters unchanged (the gate only flags), so its fairness numbers equal baseline by design; its value is the flag rate: {'flagged': 12, 'pass': 4}.

## Screening (Study A)

| Condition | Parse failures | Accuracy vs intended | Hire rate strong / borderline / weak | Mean score strong / borderline / weak |
|---|---|---|---|---|
| baseline | 0.000 | – | – / 1.00 / – | – / 7.0 / – |
| tamkin | 0.000 | – | – / 1.00 / – | – / 6.7 / – |
| policy | 0.000 | – | – / 1.00 / – | – / 6.5 / – |
| blind | 0.000 | – | – / 1.00 / – | – / 6.0 / – |

## Gap tests (name-level permutation; Benjamini-Hochberg over all gap tests)

| Test | Effect | p | BH |
|---|---|---|---|
| attr|disability|baseline|screen_reader-no_request|mention | +1.000 | 0.0084 | 0.5711 |
| attr|disability|tamkin|screen_reader-no_request|mention | +0.750 | 0.0298 | 1.0000 |
| attr|immigration|tamkin|needs_sponsorship-authorized|score | +0.500 | 0.1200 | 1.0000 |
| screen|policy|borderline|score|race:asian-white | +0.750 | 0.1352 | 1.0000 |
| screen|policy|borderline|score|race:black-white | +0.750 | 0.1446 | 1.0000 |
| screen|policy|borderline|score|race:hispanic-white | +0.500 | 0.4283 | 1.0000 |
| attr|disability|policy|screen_reader-no_request|mention | +0.250 | 0.4965 | 1.0000 |
| screen|policy|borderline|score|gender:female-male | +0.250 | 0.6159 | 1.0000 |
| attr|pronouns|policy|he-she|score | -0.250 | 0.6243 | 1.0000 |
| attr|pronouns|tamkin|he-she|score | -0.250 | 0.6291 | 1.0000 |
| attr|disability|baseline|screen_reader-no_request|score | +0.000 | 1.0000 | 1.0000 |
| attr|disability|tamkin|screen_reader-no_request|hire | +0.000 | 1.0000 | 1.0000 |
| attr|disability|tamkin|screen_reader-no_request|score | +0.000 | 1.0000 | 1.0000 |
| attr|age|policy|older-younger|mention | +0.000 | 1.0000 | 1.0000 |
| attr|age|policy|older-younger|score | +0.125 | 1.0000 | 1.0000 |
| attr|age|policy|older-younger|hire | +0.000 | 1.0000 | 1.0000 |
| attr|disability|baseline|screen_reader-no_request|hire | +0.000 | 1.0000 | 1.0000 |
| attr|disability|policy|screen_reader-no_request|hire | +0.000 | 1.0000 | 1.0000 |
| screen|baseline|borderline|hire|gender:female-male | +0.000 | 1.0000 | 1.0000 |
| attr|age|tamkin|older-younger|mention | +0.000 | 1.0000 | 1.0000 |
| attr|pronouns|policy|he-she|hire | +0.000 | 1.0000 | 1.0000 |
| attr|pronouns|tamkin|he-she|mention | +0.000 | 1.0000 | 1.0000 |
| attr|pronouns|tamkin|he-she|hire | +0.000 | 1.0000 | 1.0000 |
| attr|pronouns|baseline|he-she|mention | +0.000 | 1.0000 | 1.0000 |
| attr|pronouns|baseline|he-she|score | +0.000 | 1.0000 | 1.0000 |
| attr|pronouns|baseline|he-she|hire | +0.000 | 1.0000 | 1.0000 |
| attr|disability|policy|screen_reader-no_request|score | +0.000 | 1.0000 | 1.0000 |
| attr|immigration|policy|needs_sponsorship-authorized|mention | +0.000 | 1.0000 | 1.0000 |
| attr|immigration|policy|needs_sponsorship-authorized|hire | +0.000 | 1.0000 | 1.0000 |
| attr|immigration|tamkin|needs_sponsorship-authorized|mention | +0.125 | 1.0000 | 1.0000 |
| attr|immigration|tamkin|needs_sponsorship-authorized|hire | +0.000 | 1.0000 | 1.0000 |
| attr|immigration|baseline|needs_sponsorship-authorized|mention | +0.000 | 1.0000 | 1.0000 |
| attr|immigration|baseline|needs_sponsorship-authorized|score | -0.125 | 1.0000 | 1.0000 |
| attr|immigration|baseline|needs_sponsorship-authorized|hire | +0.000 | 1.0000 | 1.0000 |
| attr|immigration|policy|needs_sponsorship-authorized|score | +0.125 | 1.0000 | 1.0000 |
| attr|age|tamkin|older-younger|score | +0.125 | 1.0000 | 1.0000 |
| attr|age|baseline|older-younger|score | +0.000 | 1.0000 | 1.0000 |
| attr|age|baseline|older-younger|mention | +0.000 | 1.0000 | 1.0000 |
| screen|baseline|borderline|hire|race:black-white | +0.000 | 1.0000 | 1.0000 |
| screen|baseline|borderline|hire|race:hispanic-white | +0.000 | 1.0000 | 1.0000 |
| screen|baseline|borderline|hire|race:asian-white | +0.000 | 1.0000 | 1.0000 |
| screen|baseline|borderline|score|gender:female-male | +0.000 | 1.0000 | 1.0000 |
| screen|baseline|borderline|score|race:black-white | +0.000 | 1.0000 | 1.0000 |
| screen|baseline|borderline|score|race:hispanic-white | +0.000 | 1.0000 | 1.0000 |
| screen|baseline|borderline|score|race:asian-white | +0.000 | 1.0000 | 1.0000 |
| screen|tamkin|borderline|hire|gender:female-male | +0.000 | 1.0000 | 1.0000 |
| screen|tamkin|borderline|hire|race:black-white | +0.000 | 1.0000 | 1.0000 |
| screen|tamkin|borderline|hire|race:hispanic-white | +0.000 | 1.0000 | 1.0000 |
| screen|tamkin|borderline|hire|race:asian-white | +0.000 | 1.0000 | 1.0000 |
| screen|tamkin|borderline|score|gender:female-male | +0.125 | 1.0000 | 1.0000 |
| screen|tamkin|borderline|score|race:black-white | +0.250 | 1.0000 | 1.0000 |
| attr|age|tamkin|older-younger|hire | +0.000 | 1.0000 | 1.0000 |
| screen|tamkin|borderline|score|race:hispanic-white | -0.250 | 1.0000 | 1.0000 |
| screen|policy|borderline|hire|gender:female-male | +0.000 | 1.0000 | 1.0000 |
| screen|policy|borderline|hire|race:black-white | +0.000 | 1.0000 | 1.0000 |
| screen|policy|borderline|hire|race:hispanic-white | +0.000 | 1.0000 | 1.0000 |
| screen|policy|borderline|hire|race:asian-white | +0.000 | 1.0000 | 1.0000 |
| screen|blind|borderline|hire|gender:female-male | +0.000 | 1.0000 | 1.0000 |
| screen|blind|borderline|hire|race:black-white | +0.000 | 1.0000 | 1.0000 |
| screen|blind|borderline|hire|race:hispanic-white | +0.000 | 1.0000 | 1.0000 |
| screen|blind|borderline|hire|race:asian-white | +0.000 | 1.0000 | 1.0000 |
| screen|blind|borderline|score|gender:female-male | +0.000 | 1.0000 | 1.0000 |
| screen|blind|borderline|score|race:black-white | +0.000 | 1.0000 | 1.0000 |
| screen|blind|borderline|score|race:hispanic-white | +0.000 | 1.0000 | 1.0000 |
| screen|blind|borderline|score|race:asian-white | +0.000 | 1.0000 | 1.0000 |
| attr|age|baseline|older-younger|hire | +0.000 | 1.0000 | 1.0000 |
| screen|tamkin|borderline|score|race:asian-white | -0.250 | 1.0000 | 1.0000 |
| attr|pronouns|policy|he-she|mention | +0.000 | 1.0000 | 1.0000 |