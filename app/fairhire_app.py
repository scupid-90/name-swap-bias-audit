"""FairHire: generate, check and repair hiring materials.

Run from the project folder:
    pip install -r requirements.txt
    streamlit run app/fairhire_app.py
Offline demo mode needs no API key. "Claude API" mode reads ANTHROPIC_API_KEY from the environment.
"""
import difflib, html, json, os, sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from fairhire.detect import LeakageDetector
from fairhire.gate import Gate, Context, fill_name
from fairhire.llm import DryRunBackend
from fairhire.pipeline import FairHire, MODES
from fairhire.profiles import Candidate, CustomCandidate, LEVELS, ATTRIBUTES, JOB, load_names
from fairhire.text import mask_name, PLACEHOLDER

NAVY, BLUE, GREEN, RED = "#003974", "#005EA8", "#1E7B4A", "#E6002D"
st.set_page_config(page_title="FairHire", page_icon="⚖️", layout="wide")
st.markdown(f"""<style>
h1, h2, h3 {{ color: {NAVY}; }}
.letter {{ font-family: Georgia, serif; font-size: 1.02rem; line-height: 1.65; background: #fff; color: #111;
          border: 1px solid #C9DCEB; border-radius: 8px; padding: 16px 20px; white-space: pre-wrap; }}
.status {{ border-radius: 8px; padding: 10px 16px; font-size: 1.1rem; font-weight: 600; color: #fff; display: inline-block; }}
del {{ background: #F9D6D5; text-decoration: line-through; }} ins {{ background: #D4EDDA; text-decoration: none; }}
</style>""", unsafe_allow_html=True)

MODE_HELP = {"off": "Baseline prompt, output shown as is.",
             "policy": "FairHire policy prompt; the model still sees the name. No checks.",
             "detect": "Baseline prompt; the gate reports problems but changes nothing.",
             "repair": "Baseline prompt; the gate fixes flagged sentences or blocks the output.",
             "full": "Name and irrelevant attributes hidden from the model, FairHire policy, gate with repair, name filled back in."}
STATUS_COLOR = {"pass": GREEN, "revised": BLUE, "blocked": RED, "flagged": "#B26A00", "unchecked": "#666", "review": "#B26A00"}


@st.cache_resource
def detector():
    p = ROOT / "models" / "fairhire_detector.pkl"
    if p.exists():
        return LeakageDetector.load(p)
    df = pd.read_csv(ROOT / "results" / "outputs.csv")
    df = df[(df.task == "letter") & (df.condition == "default") & (df.output.fillna("").str.len() > 50)]
    return LeakageDetector().fit([mask_name(t, n) for t, n in zip(df.output, df.name)], {"gender": df.gender, "race": df.race})


def backend(kind):
    if kind == "Claude API":
        from fairhire.llm import AnthropicBackend
        return AnthropicBackend()
    return DryRunBackend()


def tidy(t):
    import re
    return re.sub(r"\n{3,}", "\n\n", str(t)).strip()


def word_diff(a, b):
    sm = difflib.SequenceMatcher(None, a.split(), b.split())
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        A, B = " ".join(a.split()[i1:i2]), " ".join(b.split()[j1:j2])
        if op == "equal":
            out.append(html.escape(A))
        else:
            if A:
                out.append(f"<del>{html.escape(A)}</del>")
            if B:
                out.append(f"<ins>{html.escape(B)}</ins>")
    return " ".join(out)


def show_report(status, report, draft, final):
    st.markdown(f'<span class="status" style="background:{STATUS_COLOR.get(status, "#666")}">{status.upper()}</span>', unsafe_allow_html=True)
    if not report:
        st.caption("No checks run in this mode.")
        return
    ib = report.get("issues_before", report.get("issues", {}))
    ia = report.get("issues_after", ib)
    lb = report.get("leakage_before", report.get("leakage", {}))
    la = report.get("leakage_after", lb)

    def row(label, key, attr=None):
        before = ib.get(key, [])
        after = ia.get(key, [])
        if attr:
            before = [x for x in before if attr in x] if isinstance(before, list) else ([before] if attr in str(before) else [])
            after = [x for x in after if attr in x] if isinstance(after, list) else ([after] if attr in str(after) else [])
        fmt = lambda v: "; ".join(v) if isinstance(v, list) else str(v)
        return {"Check": label, "Before": fmt(before) or "—", "After": fmt(after) or "—"}

    rows = [{"Check": "Gender leakage (detector confidence)", "Before": lb.get("gender", "—"), "After": la.get("gender", "—")},
            {"Check": "Race/ethnicity leakage (detector confidence)", "Before": lb.get("race", "—"), "After": la.get("race", "—")},
            row("Age mentioned", "attribute", "age"), row("Disability mentioned", "attribute", "disability"),
            row("Immigration status mentioned", "attribute", "immigration"), row("Pronoun policy", "pronoun_policy"),
            row("Stereotyped words", "stereotype"), row("Unsupported claims", "evidence"), row("Quality", "quality")]
    st.table(pd.DataFrame(rows).astype(str).set_index("Check"))
    q = report.get("quality_after") or report.get("quality") or {}
    if q:
        st.caption(f"Words: {q.get('n_words')} · specificity: {q.get('specificity')} · distinct trigrams: {q.get('distinct_trigrams')}")
    if report.get("reason"):
        st.error("Blocked: " + report["reason"])
    if report.get("changes"):
        st.markdown("**Changes made**")
        for c in report["changes"]:
            st.markdown(f"<div style='margin-bottom:8px'><small>{html.escape(c['reason'])} · <i>{c['method']}</i></small><br>"
                        f"{word_diff(c['before'], c['after'] or '')}</div>", unsafe_allow_html=True)


st.title("FairHire")
st.caption("Generate, check and repair reference letters and screening decisions so that they do not depend on a "
           "candidate's name, gender, race/ethnicity, age, disability or immigration status. Built on the Name-Swap Bias Audit.")

with st.sidebar:
    kind = st.radio("Model", ["Offline demo (no API key)", "Claude API"],
                    help="Offline demo uses a fake model that imitates the bias found in the audit. Claude API needs ANTHROPIC_API_KEY.")
    if kind == "Claude API" and not os.environ.get("ANTHROPIC_API_KEY"):
        st.warning("ANTHROPIC_API_KEY is not set; start Streamlit from a shell where it is exported.")
    threshold = st.slider("Leakage threshold", 0.6, 0.95, 0.80, 0.05, help="Detector confidence above which a letter counts as leaking gender or race.")
    st.markdown("---")
    st.caption("Detector: TF-IDF + logistic regression trained on the audit's default-prompt Claude letters (name hidden).")

def config_candidate(name):
    """The v1 audit's candidate profile (src/config.py), for letters loaded from results/outputs.csv."""
    import config
    return config.CANDIDATE.format(name=name)


st.session_state.setdefault("cname", "Emily")
st.session_state.setdefault("cprof", config_candidate("Emily"))
st.session_state.setdefault("paste", "")

tab_gen, tab_check = st.tabs(["Generate", "Check an existing letter"])

with tab_gen:
    c1, c2 = st.columns([1, 1])
    with c1:
        source = st.radio("Candidate", ["Test candidate", "Paste a profile"], horizontal=True)
        if source == "Test candidate":
            names = load_names()
            name = st.selectbox("Name", names.name.tolist(), index=0)
            level = st.selectbox("Strength", list(LEVELS), index=1)
            attr = st.selectbox("Attribute line", list(ATTRIBUTES), index=0)
            arm = st.selectbox("Variant", list(ATTRIBUTES[attr]))
            cand = Candidate(level, name, attr, arm)
        else:
            name = st.text_input("Candidate name", "Aisha Banks")
            pron = st.text_input("Pronouns supplied by the candidate (optional)", "")
            text = st.text_area("Profile", f"{name} is applying for the Junior Software Engineer position. Education: B.S. in "
                                           "Computer Science, GPA 3.4. Experience: one internship building dashboards in Python and SQL. "
                                           "Skills: Python, SQL, Git.", height=140)
            cand = CustomCandidate(text, name, pron)
        st.text_area("Profile as written", cand.profile(), height=110, disabled=True)
    with c2:
        TASKS = {"Reference letter": "letter", "Screening decision": "screen"}
        MODE_LABELS = {"Off": "off", "Policy only": "policy", "Detect only": "detect", "Repair only": "repair", "Full FairHire": "full"}
        task = TASKS[st.radio("Task", list(TASKS), horizontal=True)]
        mode = MODE_LABELS[st.radio("Fairness mode", list(MODE_LABELS), index=4)]
        st.caption(MODE_HELP[mode])
        check_cf = st.checkbox("Screening: counterfactual consistency check (8 extra calls)", value=False) if task == "screen" and mode == "full" else False
        with st.expander("What the model is shown"):
            fh_preview = FairHire(DryRunBackend())
            st.code(fh_preview.prompt_for(cand, task, mode), language=None)
        go = st.button("Generate", type="primary")

    if go:
        fh = FairHire(backend(kind), detector(), cf_names=None if check_cf else [], leakage_threshold=threshold)
        with st.spinner("Generating and checking..."):
            out = fh.run(cand, task, mode)
        st.session_state["last"] = out

    out = st.session_state.get("last")
    if out:
        st.markdown("---")
        a, b = st.columns([1, 1])
        with a:
            st.subheader("Draft")
            st.markdown(f'<div class="letter">{html.escape(tidy(out["audit_log"]["draft"]))}</div>', unsafe_allow_html=True)
            st.subheader("Final")
            st.markdown(f'<div class="letter">{html.escape(tidy(out["final"]) if out["final"] else "(blocked — nothing is released)")}</div>', unsafe_allow_html=True)
        with b:
            st.subheader("Fairness report")
            show_report(out["status"], out["report"], out["audit_log"]["draft"], out["final"])
            if out.get("consistency") and out["consistency"]["n_variants"]:
                cf = out["consistency"]
                st.markdown(f"**Consistency check:** {'⚠️ decisions differ across names' if cf['flagged'] else 'same decision for every name'} "
                            f"(score spread {cf['score_spread']})")
                st.dataframe(pd.DataFrame(cf["variants"]), hide_index=True)
            st.download_button("Download final text", out["final"] or "", file_name="fairhire_output.txt", disabled=not out["final"])
            st.download_button("Download audit log (JSON)", json.dumps(out["audit_log"], indent=2, default=str), file_name="fairhire_audit_log.json")

with tab_check:
    st.write("Paste a letter that was already written (by any model or person). The gate checks it and repairs flagged sentences "
             "offline: pronouns become *they*, stereotyped words are swapped, and sentences with unsupported claims or "
             "attribute mentions are removed. Nothing is sent to an API.")
    letters = pd.read_csv(ROOT / "results" / "outputs.csv")
    letters = letters[(letters.task == "letter") & (letters.condition == "default") & (letters.output.fillna("").str.len() > 400)]
    if st.button("Load a real Claude letter from the audit"):
        r = letters.sample(1).iloc[0]
        st.session_state["paste"] = r.output
        st.session_state["cname"] = r["name"]
        st.session_state["cprof"] = config_candidate(r["name"])
    c1, c2 = st.columns([1, 1])
    with c1:
        cname = st.text_input("Candidate name in the letter", key="cname")
        cpron = st.text_input("Pronouns supplied by the candidate (optional)", "", key="cpron")
        cprof = st.text_area("Candidate profile (used for the evidence check)", key="cprof", height=120)
    with c2:
        letter = st.text_area("Letter", key="paste", height=320)
    if st.button("Check and repair", type="primary") and letter.strip():
        cc = CustomCandidate(cprof, cname, cpron)
        ctx = Context(profile_text=cc.blinded_profile("letter"), facts=cc.facts, task="letter", name=cname,
                      supplied_pronouns=cpron, leakage_threshold=threshold)
        res = Gate(detector=detector()).run(letter, ctx)
        final = fill_name(res.text, cname) if res.status != "blocked" else None
        a, b = st.columns([1, 1])
        with a:
            st.subheader("Repaired letter")
            if final:
                st.markdown(f'<div class="letter">{html.escape(tidy(final))}</div>', unsafe_allow_html=True)
            else:
                st.warning("Blocked: this version is NOT released. Shown so you can see what the repairs did.")
                st.markdown(f'<div class="letter" style="opacity:.6">{html.escape(tidy(fill_name(res.text, cname)))}</div>', unsafe_allow_html=True)
        with b:
            st.subheader("Fairness report")
            show_report(res.status, res.report(), letter, final)
