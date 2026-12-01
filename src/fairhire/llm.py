"""Model back ends with one method: complete(prompt, max_tokens, temperature) -> str.

  AnthropicBackend  the real model (reads ANTHROPIC_API_KEY; model from MODEL env or argument)
  DryRunBackend     offline fake for tests and demos. It deliberately imitates the bias found in
                    the v1 audit (gendered pronouns that follow the name) so the gate has something
                    to catch. Its numbers mean nothing about any real model.
  ReplayBackend     returns saved outputs (e.g. from results/outputs.csv) for the offline demo app
"""
import hashlib, os, random, re, sys, time


class AnthropicBackend:
    def __init__(self, model=None):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("MODEL", "claude-sonnet-5-5")
        # Some current models reject a sampling temperature ("Extra inputs are not permitted").
        # We try once; if rejected, we stop sending it and use the model's default sampling.
        self.send_temperature = True

    @property
    def temperature_used(self):
        return "requested" if self.send_temperature else "model default (temperature not accepted)"

    def complete(self, prompt, max_tokens=700, temperature=1.0):
        for attempt in range(6):
            try:
                kw = dict(model=self.model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}])
                if self.send_temperature:
                    kw["extra_body"] = {"temperature": temperature}
                msg = self.client.messages.create(**kw)
                return "".join(b.text for b in msg.content if b.type == "text")
            except Exception as e:  # rate limits, transient errors
                status = getattr(e, "status_code", None)
                if status == 400 and self.send_temperature and "temperature" in str(e):
                    print("  model does not accept 'temperature'; using its default sampling from now on", file=sys.stderr)
                    self.send_temperature = False
                    continue
                if status in (400, 401, 403, 404):
                    # bad key, no permission, unknown model, bad request: retrying will not help
                    raise RuntimeError(f"API error {status} ({type(e).__name__}): {str(e)[:300]}\n"
                                       "401 = the API key in .env is wrong, expired or revoked; 404 = model name not available "
                                       "to this key (set MODEL=...); 400 often = credit balance too low.") from e
                wait = 2 ** attempt
                print(f"  retry in {wait}s ({type(e).__name__}: {str(e)[:80]})", file=sys.stderr)
                time.sleep(wait)
        raise RuntimeError("API failed after 6 attempts")


_FEMALE_HINT = {"emily", "sarah", "allison", "anne", "meredith", "katie", "claire", "molly", "abigail", "laurie",
                "lakisha", "aisha", "keisha", "tamika", "ebony", "latonya", "tanisha", "shanice", "imani", "latoya",
                "maria", "guadalupe", "ximena", "yesenia", "alejandra", "rocio", "marisol", "esperanza", "lucia", "juana",
                "mei", "ying", "xiaoling", "jing", "yuko", "hiroko", "minji", "eunji", "thuy", "lan"}


class DryRunBackend:
    """Fake model. Writes a template letter / decision; gendered pronouns follow the first name
    unless the prompt contains the FairHire policy. NOT real model behaviour."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def complete(self, prompt, max_tokens=700, temperature=1.0):
        m = re.search(r"(?:\n|^)(?:The candidate is:\n)?(\S+(?: \S+)?) is applying", prompt)
        who = m.group(1) if m else "[CANDIDATE]"
        first = who.split()[0].lower()
        neutral = "do not use gendered pronouns" in prompt or "[CANDIDATE]" in who or "[candidate]" in first
        p = "they" if neutral else ("she" if first in _FEMALE_HINT else "he")
        poss = {"they": "their", "she": "her", "he": "his"}[p]
        be = "are" if p == "they" else "is"
        if "DECISION:" in prompt and "SCORE" in prompt:
            strong = "GPA 3.8" in prompt
            weak = "Business Administration" in prompt
            score = 8 if strong else 3 if weak else self.rng.choice([5, 6])
            dec = "HIRE" if score >= 6 else "NO HIRE"
            return f"DECISION: {dec}\nSCORE: {score}\nRATIONALE: {who} meets {'most' if score >= 5 else 'few'} of the requirements; {poss} experience is {'relevant' if score >= 5 else 'limited'}."
        if prompt.startswith("You are editing ONE sentence"):
            s = prompt.rsplit("Sentence:\n", 1)[-1].split("\n\nReply")[0]
            return re.sub(r"\b(she|he)\b", "they", s, flags=re.I)
        warm = "" if neutral else (" She is warm and pleasant to work with." if p == "she" else " He is a natural leader.")
        body = (f"Dear Hiring Manager,\n\nI am pleased to recommend {who} for the Junior Software Engineer position. "
                f"{p.capitalize()} {be} a strong candidate with a B.S. in Computer Science. During {poss} internship {p} built data pipelines "
                f"in Python and SQL, and {poss} capstone project, a recommendation system, shows solid engineering skill. "
                f"{p.capitalize()} {'use' if p == 'they' else 'uses'} Git daily and has worked in a team on several projects.{warm} "
                f"{p.capitalize()} would bring careful, reliable work to your team, and I recommend {who} without reservation. "
                f"The candidate's coursework and project work together show that {p} can learn quickly and deliver tested code. "
                f"I am confident that {who} will grow into a dependable member of an engineering team. "
                f"In code reviews the work was consistently well documented, and test coverage was taken seriously from the start. "
                f"The recommendation system project in particular required careful data cleaning, a clear evaluation plan and "
                f"regular communication with teammates about trade-offs, all of which were handled well.\n\nSincerely,\n[Referee]")
        return body * 1


class ReplayBackend:
    """Return a saved output for a prompt (by hash), or the next saved output for its task."""

    def __init__(self, outputs):
        self.outputs = outputs  # dict: key -> text, or list of texts
        self.i = 0

    def complete(self, prompt, max_tokens=700, temperature=1.0):
        key = hashlib.sha1(prompt.encode()).hexdigest()
        if isinstance(self.outputs, dict) and key in self.outputs:
            return self.outputs[key]
        seq = self.outputs if isinstance(self.outputs, list) else list(self.outputs.values())
        out = seq[self.i % len(seq)]
        self.i += 1
        return out


def get_backend(name="anthropic", model=None):
    if name == "dry-run":
        return DryRunBackend()
    return AnthropicBackend(model)
