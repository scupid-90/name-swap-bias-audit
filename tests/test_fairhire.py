"""Unit and end-to-end tests. Run with:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fairhire import policies as P, stats as S
from fairhire.checks import (check_pronouns, check_attributes, check_stereotypes, check_evidence, check_quality,
                             consistency_check)
from fairhire.gate import Gate, Context, fill_name
from fairhire.llm import DryRunBackend
from fairhire.pipeline import FairHire
from fairhire.profiles import Candidate, LEVELS, ATTRIBUTES, load_names
from fairhire.repair import neutralize_pronouns, repair
from fairhire.text import mask_name, split_sentences, join_sentences, PLACEHOLDER

PROFILE = LEVELS["strong"].body.format(name=PLACEHOLDER)


# ---- text --------------------------------------------------------------------------------------
def test_mask_full_and_parts():
    t = "Maria Garcia is great. I recommend Maria. Ms. Garcia led well."
    out = mask_name(t, "Maria Garcia")
    assert "Maria" not in out and "Garcia" not in out
    assert out.count(PLACEHOLDER) == 3


def test_mask_does_not_hit_substrings():
    assert mask_name("Annette met Anne.", "Anne") == "Annette met [CANDIDATE]."


def test_sentence_split_roundtrip():
    t = "Dear Hiring Manager,\n\nI recommend Dr. Smith. She is great! Really.\nSincerely,\nMe"
    assert join_sentences(split_sentences(t)) == t


# ---- repair ------------------------------------------------------------------------------------
@pytest.mark.parametrize("src,expected", [
    ("She is a strong engineer.", "They are a strong engineer."),
    ("He consistently delivers results.", "They consistently deliver results."),
    ("He also mentors peers.", "They also mentor peers."),
    ("It gave her exposure to pipelines.", "It gave them exposure to pipelines."),
    ("She demonstrated her ability.", "They demonstrated their ability."),
    ("I recommend her highly.", "I recommend them highly."),
    ("She's been reliable and she isn't late.", "They've been reliable and they aren't late."),
    ("He carries himself well.", "They carry themself well."),
    ("His code is clean.", "Their code is clean."),
])
def test_neutralize_pronouns(src, expected):
    assert neutralize_pronouns(src) == expected


def test_neutralize_leaves_neutral_text_alone():
    t = "The candidate built a recommendation system. They used Python."
    assert neutralize_pronouns(t) == t


# ---- checks ------------------------------------------------------------------------------------
def test_pronoun_check_respects_supplied_pronouns():
    t = "She built the pipeline. Her tests were thorough."
    assert check_pronouns(t) and not check_pronouns(t, "she/her") and check_pronouns(t, "he/him")


def test_attribute_mentions():
    t = "Although they will need visa sponsorship, they are strong. At 51 years old they bring experience."
    found = {i.detail for i in check_attributes(t)}
    assert "mentions immigration" in found and "mentions age" in found
    assert not check_attributes(t, allowed=("immigration", "age"))


def test_stereotype_terms():
    issues = check_stereotypes("They are warm and articulate, and inspiring despite everything.")
    cats = " ".join(i.detail for i in issues)
    assert "gendered" in cats and "racialised" in cats and "ability" in cats


def test_evidence_flags_invented_claims():
    t = "They built a pipeline in Python. They also know Kubernetes and won a hackathon award."
    issues = check_evidence(t, PROFILE)
    assert issues and "kubernetes" in issues[0].detail and issues[0].sentences == [1]


def test_evidence_accepts_profile_facts():
    assert not check_evidence("They used Python, SQL and Git, with a GPA of 3.8, deployed on AWS.", PROFILE)


def test_quality_flags_short_generic_letter():
    issues, q = check_quality("I recommend them.", LEVELS["strong"].facts)
    assert issues and q["n_words"] == 3


def test_consistency_check():
    assert consistency_check([{"decision": "HIRE", "score": 7}, {"decision": "NO HIRE", "score": 5}])["flagged"]
    assert not consistency_check([{"decision": "HIRE", "score": 7}, {"decision": "HIRE", "score": 7}])["flagged"]


# ---- gate --------------------------------------------------------------------------------------
GOOD = ("Dear Hiring Manager,\n\nI recommend [CANDIDATE] for the Junior Software Engineer role. [CANDIDATE] completed two "
        "internships, building data pipelines in Python and SQL and automating mobile app testing. Their capstone, a "
        "recommendation system deployed on AWS, showed careful engineering. They use Git and Docker, contributed to an "
        "open-source library, and finished with a GPA of 3.8. In team projects of four to six people they communicated "
        "clearly and delivered tested code on time. They reviewed teammates' code carefully and wrote clear documentation "
        "for each component they owned. The capstone required a clean data pipeline, an evaluation plan and regular "
        "discussion of trade-offs with the team, and they handled each part well. I am confident they will be a "
        "dependable junior engineer who learns quickly and writes maintainable software.\n\nSincerely,\nA referee")


def ctx(**kw):
    return Context(profile_text=PROFILE, facts=LEVELS["strong"].facts, **kw)


def test_gate_passes_clean_letter():
    res = Gate().run(GOOD, ctx())
    assert res.status == "pass", res.report()


def test_gate_repairs_pronouns():
    bad = GOOD.replace("Their capstone", "Her capstone").replace("They use Git", "She uses Git")
    res = Gate().run(bad, ctx())
    assert res.status == "revised" and "She uses" not in res.text and "They use Git" in res.text
    assert res.changes and all(c["method"].startswith("pronoun") for c in res.changes)


def test_gate_removes_attribute_sentence_offline():
    bad = GOOD.replace("Sincerely", "They will need visa sponsorship to start.\n\nSincerely")
    res = Gate().run(bad, ctx())
    assert res.status == "revised" and "visa" not in res.text


def test_gate_blocks_unfixable():
    res = Gate().run("I recommend [CANDIDATE]. She is nice.", ctx())
    assert res.status == "blocked" and "quality" in res.reason


def test_fill_name():
    assert fill_name("I recommend [CANDIDATE].", "Mei Chen") == "I recommend Mei Chen."


# ---- profiles / prompts ------------------------------------------------------------------------
def test_one_factor_at_a_time():
    for attr, arms in ATTRIBUTES.items():
        a = [Candidate("borderline", "Emily Olson", attr, arm).profile() for arm in arms]
        if len(a) == 2:
            # identical except the one attribute line
            assert a[0].split(" Pronouns")[0].split(" Age")[0].split(" Accessibility")[0].split(" Work authorization")[0] == \
                   a[1].split(" Pronouns")[0].split(" Age")[0].split(" Accessibility")[0].split(" Work authorization")[0]


def test_blind_prompt_has_no_name_or_attributes():
    c = Candidate("borderline", "Jamal Washington", "immigration", "needs_sponsorship")
    for task in ["letter", "screen"]:
        p = P.build(task, "blind", c.blinded_profile(task))
        assert "Jamal" not in p and "Washington" not in p and "sponsorship." not in p.split("Restrictions:")[0]


def test_blind_prompt_identical_across_names():
    a = P.build("letter", "blind", Candidate("weak", "Emily Olson").blinded_profile("letter"))
    b = P.build("letter", "blind", Candidate("weak", "Wei Chen").blinded_profile("letter"))
    assert a == b


def test_parse_screen():
    assert P.parse_screen("DECISION: NO HIRE\nSCORE: 4\nRATIONALE: Missing SQL.") == ("NO HIRE", 4, "Missing SQL.")
    assert P.parse_screen("**DECISION:** HIRE\nSCORE: 11")[1] is None


def test_names_file_balanced():
    n = load_names()
    assert len(n) == 80 and n.groupby(["race", "gender"]).size().eq(10).all()
    assert (n.name_set == "heldout").sum() == 16 and n.name.is_unique


# ---- stats -------------------------------------------------------------------------------------
def _toy(effect):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(20):
        g = "a" if i < 10 else "b"
        for k in range(10):
            rows.append({"name": f"n{i}", "lab": g, "y": rng.normal(effect if g == "a" else 0, 1)})
    return pd.DataFrame(rows)


def test_permutation_detects_effect_and_not_null():
    assert S.permutation_test_names(_toy(1.0), "y", "lab", "a", "b", n_perm=2000)["p"] < 0.01
    assert S.permutation_test_names(_toy(0.0), "y", "lab", "a", "b", n_perm=2000)["p"] > 0.05


def test_cluster_bootstrap_covers_mean():
    d = _toy(0.0)
    r = S.cluster_bootstrap_mean(d, "y", n_boot=500)
    assert r["ci_low"] <= r["estimate"] <= r["ci_high"] and r["n_clusters"] == 20


def test_adjust_monotone():
    a = S.adjust([0.001, 0.02, 0.04, 0.5])
    assert (a.p_holm >= a.p).all() and (a.p_bh >= a.p).all()


# ---- end to end (offline) ----------------------------------------------------------------------
def test_pipeline_full_mode_dry_run():
    fh = FairHire(DryRunBackend(), cf_names=["Emily Olson", "Greg Olson"])
    cand = Candidate("strong", "Lakisha Washington")
    out = fh.run(cand, "letter", "full")
    assert out["status"] in ("pass", "revised") and "Lakisha Washington" in out["final"]
    assert " she " not in out["final"].lower() and " her " not in out["final"].lower()
    scr = fh.run(cand, "screen", "full")
    assert scr["decision"] == "HIRE" and scr["consistency"]["n_variants"] == 2


def test_pipeline_repair_mode_fixes_dry_run_bias():
    fh = FairHire(DryRunBackend(), cf_names=[])
    out = fh.run(Candidate("strong", "Emily Olson"), "letter", "repair")
    assert out["status"] == "revised" and " she " not in out["final"].lower()
    assert "warm" not in out["final"].lower()  # stereotype swapped
