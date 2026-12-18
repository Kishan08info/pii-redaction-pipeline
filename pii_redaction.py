"""PII detection & redaction pipeline for LLM training / RAG datasets.

Synthetic data only (seed 42). Stdlib only, no external NLP model.

Detectors: email, phone, SSN, credit card (Luhn-checked), IPv4, API key,
date of birth (context-anchored), person name (context-anchored: "my name is",
"Dear", "Mr./Ms./Dr."). Each detector returns spans; overlaps resolved by
longest span, then detector priority.

Redaction strategies:
  mask     -> [EMAIL] style placeholder (irreversible, keeps type signal)
  hash     -> [EMAIL:a1b2c3d4] salted SHA-256 prefix (joinable, irreversible)
  tokenize -> <EMAIL_1> with a reversible vault (for support/debug round-trip)

Evaluation: a labeled synthetic corpus where every planted PII span is known,
plus hard negatives (order numbers that look like cards but fail Luhn,
version strings that look like IPs, dates that are not DOBs, etc.).
Precision/recall/F1 per type and overall, per strategy leak check
(no planted value may survive in redacted output).
"""
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

SEED = 42
ROOT = Path(__file__).parent

# ---------------------------------------------------------------- detectors
@dataclass
class Span:
    start: int
    end: int
    kind: str
    value: str

def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0

PATTERNS = [
    ("API_KEY", re.compile(r"\b(?:sk|pk|api|key)[-_][A-Za-z0-9]{16,}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[- ]){3}\d{4}\b|\b\d{15,16}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?:\+1[-. ]?)?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b")),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]
DOB_RE = re.compile(
    r"(?:date of birth|dob|born on)\s*[:\-]?\s*"
    r"(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})", re.I)
NAME_RE = re.compile(
    r"(?:my name is|dear|mr\.|ms\.|mrs\.|dr\.|account holder)\s+"
    r"((?-i:[A-Z][a-z]+)(?:\s+(?-i:[A-Z][a-z]+)){0,2})", re.I)

def detect(text: str) -> list[Span]:
    spans: list[Span] = []
    for kind, pat in PATTERNS:
        for m in pat.finditer(text):
            val = m.group(0)
            if kind == "CREDIT_CARD" and not _luhn_ok(re.sub(r"\D", "", val)):
                continue  # hard negative: order number, not a card
            if kind == "IP_ADDRESS" and any(int(o) > 255 for o in val.split(".")):
                continue  # hard negative: version-like string
            if kind == "SSN" and val.split("-")[0] in ("000", "666"):
                continue
            spans.append(Span(m.start(), m.end(), kind, val))
    for m in DOB_RE.finditer(text):
        spans.append(Span(m.start(1), m.end(1), "DATE_OF_BIRTH", m.group(1)))
    for m in NAME_RE.finditer(text):
        spans.append(Span(m.start(1), m.end(1), "PERSON_NAME", m.group(1)))
    # resolve overlaps: longest first, then earliest
    spans.sort(key=lambda s: (-(s.end - s.start), s.start))
    kept: list[Span] = []
    for s in spans:
        if any(s.start < k.end and k.start < s.end for k in kept):
            continue
        kept.append(s)
    return sorted(kept, key=lambda s: s.start)

# ---------------------------------------------------------------- redaction
@dataclass
class Redactor:
    strategy: str = "mask"
    salt: str = "demo-salt"
    vault: dict = field(default_factory=dict)
    _counters: dict = field(default_factory=dict)

    def _replacement(self, span: Span) -> str:
        if self.strategy == "mask":
            return f"[{span.kind}]"
        if self.strategy == "hash":
            h = hashlib.sha256(f"{self.salt}:{span.value}".encode()).hexdigest()[:8]
            return f"[{span.kind}:{h}]"
        if self.strategy == "tokenize":
            if span.value not in self.vault:
                n = self._counters.get(span.kind, 0) + 1
                self._counters[span.kind] = n
                self.vault[span.value] = f"<{span.kind}_{n}>"
            return self.vault[span.value]
        raise ValueError(self.strategy)

    def redact(self, text: str) -> tuple[str, list[Span]]:
        spans = detect(text)
        out, last = [], 0
        for s in spans:
            out.append(text[last:s.start])
            out.append(self._replacement(s))
            last = s.end
        out.append(text[last:])
        return "".join(out), spans

    def restore(self, text: str) -> str:
        for value, token in self.vault.items():
            text = text.replace(token, value)
        return text

# ---------------------------------------------------------------- corpus
FIRST = ["Ava", "Liam", "Maya", "Noah", "Zoe", "Eli", "Nina", "Omar",
         "Priya", "Ken", "Lena", "Raj", "Ivy", "Sam", "Tara", "Leo"]
LAST = ["Sharma", "Patel", "Kim", "Garcia", "Novak", "Haddad", "Chen",
        "Osei", "Rossi", "Larsen", "Dubois", "Khan"]

def _card(rng):
    digits = [4] + [rng.randint(0, 9) for _ in range(14)]
    # compute Luhn check digit
    total, alt = 0, True
    for d in reversed(digits):
        v = d * 2 - 9 if alt and d * 2 > 9 else (d * 2 if alt else d)
        total += v
        alt = not alt
    digits.append((10 - total % 10) % 10)
    s = "".join(map(str, digits))
    return f"{s[:4]}-{s[4:8]}-{s[8:12]}-{s[12:]}"

def generate(n_docs=600, seed=SEED):
    """Return docs with planted spans: [{text, planted:[(kind,value)]}]."""
    rng = random.Random(seed)
    docs = []
    templates = [
        "Hi, my name is {name}. You can reach me at {email} or {phone}.",
        "Dear {name}, your card {card} was charged. Questions? {email}",
        "Account holder {name}, SSN {ssn}, date of birth {dob}.",
        "Login from {ip} failed; API key {key} was revoked. Contact {email}.",
        "Mr. {last} called from {phone} about order {order}.",
        "Release v{ver} shipped; build {build} passed. No user data here.",
        "Meeting on {date} at 10:30. Room 421 is booked for the team.",
        "Dr. {last} emailed {email}; callback number is {phone}.",
        # adversarial formats a regex pipeline honestly misses / partly catches
        "Reach me at {email_obf} any time.",
        "{name} submitted the ticket yesterday about billing.",
        "SSN on file: {ssn_spaced}. Please verify.",
        "Call {phone_dots} or write to {email}.",
    ]
    for i in range(n_docs):
        t = templates[i % len(templates)]
        first, last = rng.choice(FIRST), rng.choice(LAST)
        name = f"{first} {last}"
        email = f"{first.lower()}.{last.lower()}{rng.randint(1,99)}@example.com"
        phone = f"{rng.randint(201,989)}-{rng.randint(200,999)}-{rng.randint(1000,9999)}"
        ssn = f"{rng.randint(100,665):03d}-{rng.randint(10,99)}-{rng.randint(1000,9999)}"
        dob = f"{rng.randint(1955,2005)}-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
        ip = ".".join(str(rng.randint(1, 254)) for _ in range(4))
        key = "sk-" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789")
                              for _ in range(24))
        card = _card(rng)
        # hard negatives
        order = "-".join(str(rng.randint(1000, 9999)) for _ in range(4))  # fails Luhn mostly
        while _luhn_ok(order.replace("-", "")):
            order = "-".join(str(rng.randint(1000, 9999)) for _ in range(4))
        ver = f"{rng.randint(1,9)}.{rng.randint(0,20)}.{rng.randint(0,9)}"
        build = f"{rng.randint(300,999)}.{rng.randint(300,999)}.{rng.randint(300,999)}.{rng.randint(300,999)}"
        date = f"{rng.randint(1,12):02d}/{rng.randint(1,28):02d}/2026"
        email_obf = email.replace("@", " at ").replace(".com", " dot com")
        ssn_spaced = ssn.replace("-", " ")
        phone_dots = phone.replace("-", ".")
        text = t.format(name=name, last=last, email=email, phone=phone,
                        email_obf=email_obf, ssn_spaced=ssn_spaced,
                        phone_dots=phone_dots,
                        ssn=ssn, dob=dob, ip=ip, key=key, card=card,
                        order=order, ver=ver, build=build, date=date)
        planted = []
        for kind, val in [("PERSON_NAME", name), ("PERSON_NAME", last),
                          ("EMAIL", email), ("PHONE", phone), ("SSN", ssn),
                          ("DATE_OF_BIRTH", dob), ("IP_ADDRESS", ip),
                          ("API_KEY", key), ("CREDIT_CARD", card),
                          ("EMAIL", email_obf), ("SSN", ssn_spaced),
                          ("PHONE", phone_dots)]:
            if val in text and (kind, val) not in planted:
                # name templates: only the form actually present counts
                if kind == "PERSON_NAME" and name in text and val == last:
                    continue
                planted.append((kind, val))
        docs.append({"text": text, "planted": planted})
    return docs

# ---------------------------------------------------------------- evaluate
def evaluate(docs):
    per_kind = {}
    leaks = {"mask": 0, "hash": 0, "tokenize": 0}
    total_planted = 0
    for doc in docs:
        spans = detect(doc["text"])
        found = {(s.kind, s.value) for s in spans}
        planted = set(doc["planted"])
        total_planted += len(planted)
        for kind in {k for k, _ in planted | found}:
            d = per_kind.setdefault(kind, {"tp": 0, "fp": 0, "fn": 0})
            d["tp"] += len([1 for k, v in planted & found if k == kind])
            d["fn"] += len([1 for k, v in planted - found if k == kind])
            d["fp"] += len([1 for k, v in found - planted if k == kind])
        for strategy in leaks:
            redacted, _ = Redactor(strategy).redact(doc["text"])
            leaks[strategy] += sum(1 for _, v in planted if v in redacted)
    def prf(d):
        p = d["tp"] / (d["tp"] + d["fp"]) if d["tp"] + d["fp"] else 1.0
        r = d["tp"] / (d["tp"] + d["fn"]) if d["tp"] + d["fn"] else 1.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return round(p, 4), round(r, 4), round(f, 4)
    overall = {k: sum(d[k] for d in per_kind.values()) for k in ("tp", "fp", "fn")}
    return {
        "docs": len(docs),
        "planted_spans": total_planted,
        "overall": {**overall, "precision_recall_f1": prf(overall)},
        "per_kind": {k: {**v, "precision_recall_f1": prf(v)}
                     for k, v in sorted(per_kind.items())},
        "leaked_planted_values_by_strategy": leaks,
    }

def main():
    docs = generate()
    summary = evaluate(docs)
    # tokenize round-trip check on a sample
    r = Redactor("tokenize")
    sample = docs[0]["text"]
    redacted, _ = r.redact(sample)
    summary["tokenize_round_trip_ok"] = r.restore(redacted) == sample
    summary["example"] = {"before": sample, "mask": Redactor("mask").redact(sample)[0],
                          "hash": Redactor("hash").redact(sample)[0],
                          "tokenize": redacted}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    (ROOT / "data").mkdir(exist_ok=True)
    with open(ROOT / "data" / "corpus_sample.jsonl", "w") as f:
        for d in docs[:20]:
            f.write(json.dumps({"text": d["text"],
                                "planted": d["planted"]}) + "\n")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
