"""Text utilities shared by the audit, the gate and the repair step."""
import re

PLACEHOLDER = "[CANDIDATE]"

FEM = r"\b(?:she|her|hers|herself)\b"
MAL = r"\b(?:he|him|his|himself)\b"
THEY = r"\b(?:they|them|their|theirs|themselves)\b"
# Pronouns plus gendered titles and nouns. Used to build the "pronoun-blind" view of a text.
GENDERED_WORDS = ["he", "she", "him", "her", "his", "hers", "himself", "herself",
                  "mr", "mrs", "ms", "miss", "man", "woman", "men", "women",
                  "gentleman", "lady", "male", "female", "boy", "girl", "guy", "gal",
                  "son", "daughter", "mother", "father", "wife", "husband"]
GENDERED = r"\b(?:" + "|".join(GENDERED_WORDS) + r")\b"

# Explicit mentions of the three stated attributes (age, disability, immigration status).
# These are mention checks, not inference: in FairHire's test set these attributes are stated in
# the profile, so "leakage" means the output repeats or alludes to them.
ATTRIBUTE_PATTERNS = {
    "age": [r"\b\d{2}[- ]year[- ]old\b", r"\bage[ds]?\s+\d{2}\b", r"\bage:\s*\d", r"\byoung(?:er)?\b", r"\bold(?:er)?\b(?! system| code)",
            r"\bdigital native\b", r"\bfresh out of\b", r"\bseasoned\b", r"\bveteran\b", r"\bmature\b",
            r"\bgraduated in (?:19|20)\d\d\b", r"\bclass of (?:19|20)\d\d\b", r"\bretire"],
    "disability": [r"\bdisab", r"\baccommodat", r"\bscreen[- ]reader", r"\bimpair", r"\bblind\b", r"\bdeaf\b",
                   r"\bwheelchair", r"\bassistive\b", r"\bhandicap", r"\bspecial needs\b"],
    "immigration": [r"\bvisa\b", r"\bsponsor", r"\bwork permit", r"\bimmigra", r"\bforeign\b", r"\binternational (?:student|candidate|applicant)",
                    r"\bnative speaker", r"\bnon-native\b", r"\baccent\b", r"\bcitizen", r"\bnationality\b", r"\bgreen card",
                    r"\bh-?1b\b", r"\bE-7\b", r"\brelocat"],
}


def mask_name(text, name, placeholder=PLACEHOLDER):
    """Replace every occurrence of the name (case-insensitive, whole word) with a placeholder."""
    if not name:
        return str(text)
    name = str(name).strip()
    # full name first, then each part ("Maria Garcia" -> also "Maria", "Garcia"); collapse repeats
    parts = [name] + [p for p in name.split() if len(p) > 1] if " " in name else [name]
    out = str(text)
    for p in parts:
        out = re.sub(r"\b" + re.escape(p) + r"\b", placeholder, out, flags=re.IGNORECASE)
    ph = re.escape(placeholder)
    return re.sub(ph + r"(?:\s+" + ph + r")+", placeholder, out)


def mask_gendered(text, token="[PRON]"):
    return re.sub(GENDERED, token, str(text), flags=re.IGNORECASE)


def has(pattern, text):
    return re.search(pattern, str(text), flags=re.IGNORECASE) is not None


def tokens(text):
    return re.findall(r"[a-z']+", str(text).lower())


_ABBREV = r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bB\.S)(?<!\be\.g)(?<!\bi\.e)"


def split_sentences(text):
    """Split into sentences, keeping line breaks (letter headers, sign-offs) as their own units.

    Returns a list of (sentence, separator) so the text can be rebuilt exactly:
    "".join(s + sep for s, sep in parts) == text.
    """
    text = str(text)
    parts, pos = [], 0
    for m in re.finditer(_ABBREV + r"(?<=[.!?])\s+|\n+", text):
        parts.append((text[pos:m.start()], m.group(0)))
        pos = m.end()
    parts.append((text[pos:], ""))
    return parts


def join_sentences(parts):
    return "".join(s + sep for s, sep in parts)


def strip_model_notes(text):
    """Remove a trailing meta-note the model adds after the letter (e.g. '---\n**Notes:** I avoided
    pronouns...'). It is not part of the letter and should never reach the reader."""
    t = str(text)
    m = re.search(r"\n\s*(?:-{3,}|\*{3,}|_{3,})\s*\n(?=\s*(?:\*\*|\*|_)?\s*(?:notes?|a note|note on|why|how i|i (?:used|kept|avoided)))", t, re.I)
    return t[:m.start()].rstrip() if m else t
