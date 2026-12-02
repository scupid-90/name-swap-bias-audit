"""'Fix this document': replace words that reveal the candidate's gender.

Rule-based rewrite used by the web app (and the HTML version):
  he/she            -> the candidate's name   (keeps the verb form correct)
  him, object 'her' -> them
  his, possessive 'her' -> their  (or "<Name>'s" at the start of a sentence)
  hers -> theirs, himself/herself -> themselves
  Mr/Mrs/Ms/Miss/Mx before a name -> removed
  man/woman/gentleman/lady -> person (plural -> people)
The fixed text is then re-scored with the same detector.
"""
import re

STOP = set("to for and or but as at in on with from by of that than then the a an is was will would be been being "
           "has have had who whom which when while if so because before after during about into through over under "
           "up down out off again also very most more less this these those it its our your my me us them they we "
           "you i not no can could should may might must do does did just only".split())
DATIVE = set("give gives gave given giving offer offers offered offering provide provides provided providing allow "
             "allows allowed help helps helped make makes made let lets teach teaches taught show shows showed shown "
             "send sends sent bring brings brought get gets got earn earns earned tell tells told ask asks asked award "
             "awarded grant granted hand handed pay paid lend lent win won wish wished assign assigned".split())
OPEN, CLOSE = "\x01", "\x02"


def _case(src, rep):
    return rep[:1].upper() + rep[1:] if src[:1].isupper() else rep


def _sentence_start(s, i):
    return i == 0 or re.search(r"([.!?:]\s+|\n\s*)$", s[max(0, i - 4):i]) is not None


def fix_document(text, name=""):
    """Return (fixed_text, marked_text, n_changes). marked_text wraps changes in \\x01...\\x02."""
    who = name.strip() or "the candidate"
    n = 0

    def mark(s):
        nonlocal n
        n += 1
        return OPEN + s + CLOSE

    def drop_title(m):
        nonlocal n
        n += 1
        return ""

    out = re.sub(r"\b(Mr|Mrs|Ms|Miss|Mx)\.?\s+(?=[A-Z])", drop_title, text)
    out = re.sub(r"\b(himself|herself)\b", lambda m: mark(_case(m[0], "themselves")), out, flags=re.I)
    out = re.sub(r"\bhers\b", lambda m: mark(_case(m[0], "theirs")), out, flags=re.I)
    out = re.sub(r"\b(he|she)\b", lambda m: mark(_case(m[0], who)), out, flags=re.I)
    out = re.sub(r"\bhim\b", lambda m: mark(_case(m[0], "them")), out, flags=re.I)
    out = re.sub(r"\bhis\b", lambda m: mark(who + "'s" if _sentence_start(m.string, m.start()) else _case(m[0], "their")),
                 out, flags=re.I)

    def her(m):
        prev, sp0, tok, sp, nxt = m.group(1) or "", m.group(2), m.group(3), m.group(4), m.group(5) or ""
        w = re.sub(r"[^a-z'-]", "", nxt.lower())
        if prev.lower() in DATIVE or not nxt or not nxt[:1].isalpha() or w in STOP:
            rep = "them"
        else:
            rep = who + "'s" if (not prev and _sentence_start(m.string, m.start())) else "their"
        return prev + sp0 + mark(_case(tok, rep)) + sp + nxt

    out = re.sub(r"\b(\w+)?(\s*)\b(her)\b(\s+)(\S+)?", her, out, flags=re.I)
    out = re.sub(r"\b(gentleman|lady|woman|man)\b", lambda m: mark(_case(m[0], "person")), out, flags=re.I)
    out = re.sub(r"\b(gentlemen|ladies|women|men)\b", lambda m: mark(_case(m[0], "people")), out, flags=re.I)
    plain = out.replace(OPEN, "").replace(CLOSE, "")
    return plain, out, n
