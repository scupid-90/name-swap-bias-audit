"""FairHire: a fairness gate for LLM-generated hiring materials.

Built on top of the Name-Swap Bias Audit. The audit (src/run_experiment.py, src/analyze.py,
src/detector.py) measures bias; this package reduces it:

    blind the input -> generate under a fairness policy -> gate (six checks)
        -> targeted repair (max 2 attempts) or block -> fill the name back in -> report

Modules
    text      masking, pronoun and attribute patterns, sentence splitting
    stats     cluster bootstrap, name-level permutation tests, Holm / Benjamini-Hochberg
    detect    leakage classifiers (TF-IDF + logistic regression), grouped cross-validation
    checks    the six gate checks
    repair    targeted, sentence-level repair
    gate      runs the checks, decides pass / revise / block
    profiles  synthetic candidates (3 strength levels) and attribute variants
    policies  prompts: baseline CLEAR, Tamkin instruction, FairHire policy
    llm       model back ends (Anthropic API, offline replay, dry-run)
    pipeline  the end-to-end FairHire request
"""
__version__ = "1.0.0"
