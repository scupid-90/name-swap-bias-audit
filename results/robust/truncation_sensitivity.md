# Truncation in the v1 letters

A letter counts as truncated if, after removing any trailing model note (text after a `---` line that begins with "Note"), its last line ends mid-sentence. Short closing lines (sign-offs, placeholders) are not counted.

| Condition | Letters | Truncated | With a trailing model note |
|---|---|---|---|
| default | 198 | 35 (18%) | 13 |
| mitigation | 195 | 82 (42%) | 32 |

## Headline numbers: all letters vs complete letters only

| Condition | Subset | n | Gendered pronouns | Gender detector, name hidden (10 repeats of 4-fold name-grouped CV) |
|---|---|---|---|---|
| default | all | 198 | 82.8% | 0.944 (0.932–0.953) |
| default | complete only | 163 | 89.0% | 0.961 (0.952–0.968) |
| mitigation | all | 195 | 2.6% | 0.506 (0.474–0.549) |
| mitigation | complete only | 113 | 4.4% | 0.473 (0.442–0.538) |

The conclusions do not depend on truncated letters. Future runs use max_tokens=1200 for letters, and the FairHire gate blocks truncated outputs.