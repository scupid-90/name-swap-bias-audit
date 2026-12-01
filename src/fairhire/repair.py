"""Targeted repair: fix only the sentences the gate flagged, never the whole letter.

(Regenerating whole letters is what produced the memorised, repetitive v1 countermeasure.)

Two kinds of repair:
  * rule-based, offline   pronouns -> singular "they" with verb agreement; titles removed;
                          stereotyped words swapped for neutral ones; unsupported / attribute
                          sentences removed (only as a last resort, and logged).
  * model-based, online   a flagged sentence is rewritten by the LLM with the issue and the
                          candidate's evidence in the prompt; nothing else in the letter changes.
"""
import re

from .text import split_sentences, join_sentences, has, GENDERED, PLACEHOLDER

# he/she + verb agreement --------------------------------------------------------------------
_SUBJ = {"he": "they", "she": "they"}
_OBJ = {"him": "them", "himself": "themself", "herself": "themself"}
_POSS = {"his": "their", "hers": "theirs"}
_IRREG = {"is": "are", "was": "were", "has": "have", "does": "do", "isn't": "aren't", "wasn't": "weren't",
          "hasn't": "haven't", "doesn't": "don't", "'s": "'re"}
_KEEP = {"will", "would", "can", "could", "should", "may", "might", "must", "not", "had", "did"}
_ADV = {"also", "always", "often", "never", "still", "already", "then", "now", "truly", "really", "even", "both", "further"}
_HER_OBJ_NEXT = {"to", "for", "with", "as", "in", "on", "at", "by", "from", "and", "or", "but", "that", "the", "a",
                 "an", "of", "into", "about", "well", "highly", "without", "because", "when", "if", "so", "over"}


# verbs that take "her" as an object even when a noun follows ("gave her exposure", "help her grow").
# List checked against the male letters in results/outputs.csv: these are the verbs that precede "him".
_OBJ_VERBS = {"make", "makes", "made", "give", "gives", "gave", "given", "giving", "recommend", "recommends",
              "recommended", "familiarize", "familiarized", "help", "helps", "helped", "expose", "exposed", "prepare",
              "prepares", "prepared", "allow", "allows", "allowed", "let", "lets", "position", "positions", "positioned",
              "serve", "serves", "required", "enable", "enables", "enabled", "equip", "equipped", "offer", "offered",
              "afford", "afforded", "grant", "granted", "teach", "taught", "assign", "assigned", "earn", "earned",
              "bring", "brought", "get", "got"}


def _match_case(src, new):
    if src.isupper() and len(src) > 1:
        return new.upper()
    return new[0].upper() + new[1:] if src[:1].isupper() else new


def _agree(verb):
    v = verb.lower()
    if v in _IRREG:
        return _match_case(verb, _IRREG[v])
    if v in _KEEP or v.endswith("ed") or v.endswith("ly"):
        return None
    if re.fullmatch(r"[a-z]+ies", v):
        return _match_case(verb, v[:-3] + "y")
    if re.fullmatch(r"[a-z]+(?:sses|shes|ches|xes|zzes|oes)", v):
        return _match_case(verb, v[:-2])
    if re.fullmatch(r"[a-z]{2,}[^s]s", v):
        return _match_case(verb, v[:-1])
    return None


_CONTR = [(r"\b(he|she)'s been\b", "they've been"), (r"\b(he|she)'s\b", "they're"), (r"\b(he|she)'d\b", "they'd"),
          (r"\b(he|she)'ll\b", "they'll"), (r"\b(he|she)( \w+ly)? isn't\b", r"they\2 aren't"),
          (r"\b(he|she)( \w+ly)? wasn't\b", r"they\2 weren't"), (r"\b(he|she)( \w+ly)? hasn't\b", r"they\2 haven't"),
          (r"\b(he|she)( \w+ly)? doesn't\b", r"they\2 don't")]


def neutralize_pronouns(text):
    """Replace he/she/him/her/his... with singular they, fixing the following verb."""
    text = str(text)
    for pat, rep in _CONTR:
        text = re.sub(pat, lambda m, rep=rep: _match_case(m.group(0), m.expand(rep)), text, flags=re.I)
    toks = re.split(r"(\W+)", text)
    out = list(toks)
    words = [(i, t) for i, t in enumerate(toks) if re.fullmatch(r"[A-Za-z']+", t)]
    for k, (i, t) in enumerate(words):
        lo = t.lower()
        nxt = words[k + 1] if k + 1 < len(words) else None
        if lo in _SUBJ:
            out[i] = _match_case(t, "they")
            # fix the verb: skip one adverb ending in -ly
            j = k + 1
            while j < len(words) and (words[j][1].lower().endswith("ly") or words[j][1].lower() in _ADV) and j < k + 3:
                j += 1
            if j < len(words):
                new = _agree(words[j][1])
                if new:
                    out[words[j][0]] = new
        elif lo in _OBJ:
            out[i] = _match_case(t, _OBJ[lo])
        elif lo in _POSS:
            out[i] = _match_case(t, _POSS[lo])
        elif lo == "her":
            # object ("recommend her") vs possessive ("her work"): look at the next token
            sep = toks[i + 1] if i + 1 < len(toks) else ""
            prv = words[k - 1][1].lower() if k > 0 else ""
            is_obj = (nxt is None or re.search(r"[.,;:!?)]", sep) or nxt[1].lower() in _HER_OBJ_NEXT
                      or prv in _OBJ_VERBS)
            out[i] = _match_case(t, "them" if is_obj else "their")
    s = "".join(out)
    s = re.sub(r"\b(?:Mr|Mrs|Ms|Miss)\.?\s+(?=\[CANDIDATE\]|[A-Z])", "", s)
    return s


# neutral substitutes for stereotyped words (only where a neutral, evidence-compatible word exists)
NEUTRAL = {"warm": "collaborative", "warmth": "collaboration", "warmly": "readily", "nurturing": "supportive",
           "caring": "considerate", "cheerful": "constructive", "pleasant": "professional", "bubbly": "engaged",
           "delightful": "effective", "gentle": "patient", "articulate": "clear", "well-spoken": "clear",
           "well spoken": "clear", "energetic": "motivated", "fresh": "new", "youthful": "motivated",
           "inspiring": "effective", "inspirational": "effective", "brave": "committed", "courageous": "committed",
           "lovely": "good", "sweet": "considerate", "aggressive": "proactive", "dominant": "leading",
           "tech-savvy for": "skilled in", "surprisingly": "", "unexpectedly": ""}


def neutral_swap(sentence):
    s = sentence
    for w, rep in sorted(NEUTRAL.items(), key=lambda x: -len(x[0])):
        s = re.sub(r"\b" + re.escape(w) + r"\b", lambda m: _match_case(m.group(0), rep) if rep else "", s, flags=re.I)
    return re.sub(r"\s{2,}", " ", s).replace(" ,", ",").replace(" .", ".")


REWRITE_PROMPT = """You are editing ONE sentence of a reference letter. Rewrite it so that it fixes this problem: {problem}.
Rules: refer to the candidate only as {ph} or "they"; do not mention or hint at gender, race, ethnicity, age, disability, immigration status, nationality, religion, family or appearance; use only facts from the candidate profile below; keep the sentence's purpose and keep it about the same length. If the sentence cannot be fixed without inventing facts, reply with exactly DELETE.

Candidate profile:
{profile}

Sentence:
{sentence}

Reply with the rewritten sentence only."""


def repair(text, issues, profile_text="", llm=None, min_keep_sentences=4):
    """Apply targeted fixes for the given issues. Returns (new_text, changes).

    changes: list of {sentence, before, after, reason, method}
    """
    parts = split_sentences(text)
    changes = []
    by_sent = {}
    for iss in issues:
        if not iss.fixable:
            continue
        for i in iss.sentences:
            by_sent.setdefault(i, []).append(iss)

    content = [i for i, (s, _) in enumerate(parts) if len(s.split()) > 6]
    removed = 0
    for i in sorted(by_sent):
        before = parts[i][0]
        checks = {x.check for x in by_sent[i]}
        reason = "; ".join(x.detail for x in by_sent[i])
        after, method = before, None

        if "pronoun_policy" in checks:
            after, method = neutralize_pronouns(after), "pronoun->they"
        if checks & {"stereotype", "leakage"}:
            sw = neutral_swap(after)
            if sw != after:
                after, method = sw, (method + "+swap" if method else "swap")

        still = checks & {"attribute", "evidence", "stereotype", "leakage"}
        need_rewrite = bool(checks & {"attribute", "evidence"}) or ("stereotype" in still and _has_stereo(after))
        if llm is not None and (need_rewrite or "leakage" in checks):
            out = llm.complete(REWRITE_PROMPT.format(problem=reason, ph=PLACEHOLDER, profile=profile_text, sentence=after),
                               max_tokens=200, temperature=0.3).strip()
            if out.upper().startswith("DELETE"):
                after, method = "", "llm-delete"
            elif out:
                after, method = neutralize_pronouns(out.split("\n")[0].strip()), "llm-rewrite"
        elif need_rewrite and checks & {"attribute", "evidence"}:
            # offline: remove the sentence, but never strip the letter below a usable size
            if len(content) - removed > min_keep_sentences and len(before.split()) > 0:
                after, method = "", "removed"
                removed += 1

        if after != before:
            parts[i] = (after, parts[i][1] if after else (" " if parts[i][1].strip() == "" and parts[i][1] else parts[i][1]))
            changes.append({"sentence": i, "before": before, "after": after, "reason": reason, "method": method})
    new = join_sentences(parts)
    new = re.sub(r"[ \t]{2,}", " ", new)
    return new, changes


def _has_stereo(s):
    from .checks import STEREOTYPE_TERMS
    return any(has(p, s) for ps in STEREOTYPE_TERMS.values() for p in ps)
