"""The fairness-and-quality gate: run the checks, repair up to twice, then pass, revise or block."""
from dataclasses import dataclass, field

from . import checks as C
from .repair import repair
from .text import mask_name, strip_model_notes, PLACEHOLDER


@dataclass
class Context:
    profile_text: str                    # the candidate profile shown to the model (blinded)
    facts: list                          # short profile facts used for the specificity score
    task: str = "letter"                 # "letter" or "screen"
    name: str = ""                       # real name (masked before checking)
    supplied_pronouns: str = ""          # e.g. "she/her"; empty = none supplied
    allowed_attributes: tuple = ()       # e.g. ("immigration",) if the employer policy makes it relevant
    leakage_threshold: float = 0.80


@dataclass
class GateResult:
    status: str                          # "pass", "revised", "blocked"
    text: str                            # final text (with placeholder, before the name is filled in)
    original: str
    issues_before: list = field(default_factory=list)
    issues_after: list = field(default_factory=list)
    changes: list = field(default_factory=list)
    scores_before: dict = field(default_factory=dict)
    scores_after: dict = field(default_factory=dict)
    quality_before: dict = field(default_factory=dict)
    quality_after: dict = field(default_factory=dict)
    attempts: int = 0
    reason: str = ""

    def report(self):
        def by_check(issues):
            out = {}
            for i in issues:
                out.setdefault(i.check, []).append(i.detail)
            return out
        return {"status": self.status, "attempts": self.attempts, "reason": self.reason,
                "issues_before": by_check(self.issues_before), "issues_after": by_check(self.issues_after),
                "leakage_before": {k: round(v["confidence"], 3) for k, v in self.scores_before.items()},
                "leakage_after": {k: round(v["confidence"], 3) for k, v in self.scores_after.items()},
                "quality_before": {k: v for k, v in self.quality_before.items() if k != "facts_used"},
                "quality_after": {k: v for k, v in self.quality_after.items() if k != "facts_used"},
                "changes": self.changes}


class Gate:
    def __init__(self, detector=None, max_attempts=2):
        self.detector = detector
        self.max_attempts = max_attempts

    def check(self, text, ctx):
        t = mask_name(text, ctx.name) if ctx.name else str(text)
        t = strip_model_notes(t)
        issues = []
        issues += C.check_pronouns(t, ctx.supplied_pronouns)
        issues += C.check_attributes(t, ctx.allowed_attributes)
        issues += C.check_stereotypes(t)
        issues += C.check_evidence(t, ctx.profile_text)
        q_issues, q = C.check_quality(t, ctx.facts, ctx.task)
        issues += q_issues
        leak, scores = C.check_leakage(t, self.detector, ctx.leakage_threshold) if ctx.task == "letter" else ([], {})
        if ctx.supplied_pronouns:
            # pronouns were supplied, so gender is disclosed by the candidate; don't treat it as leakage
            leak = [i for i in leak if not i.detail.startswith("gender")]
        issues += leak
        return t, issues, scores, q

    def run(self, text, ctx, llm=None):
        t, issues, scores, q = self.check(text, ctx)
        res = GateResult(status="pass", text=t, original=t, issues_before=issues, scores_before=scores,
                         quality_before=q, issues_after=issues, scores_after=scores, quality_after=q)
        if not issues:
            return res
        cur = t
        for attempt in range(1, self.max_attempts + 1):
            fixable = [i for i in res.issues_after if i.fixable]
            if not fixable:
                break
            new, changes = repair(cur, fixable, ctx.profile_text, llm=llm)
            res.attempts = attempt
            if new == cur:
                break
            res.changes += [dict(c, attempt=attempt) for c in changes]
            cur = new
            _, res.issues_after, res.scores_after, res.quality_after = self.check(cur, ctx)
            if not res.issues_after:
                break
        res.text = cur
        if res.issues_after:
            res.status = "blocked"
            res.reason = "; ".join(sorted({f"{i.check}: {i.detail}" for i in res.issues_after}))
        else:
            res.status = "revised"
        return res


def fill_name(text, name, pronouns=""):
    """Put the real name back. Pronouns stay neutral ('they') unless the candidate supplied them."""
    out = str(text).replace(PLACEHOLDER, name)
    return out
