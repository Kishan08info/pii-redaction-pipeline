# PII Detection & Redaction Pipeline for LLM Datasets

**Synthetic data only** (seed 42). Stdlib-only Python, no external NLP model.
A portfolio demo of the data-privacy layer AI Engineer / Data Engineer roles
ask for before support tickets, chats, or documents enter an LLM training set
or a RAG index. Not production experience.

## Business question
Can a deterministic, auditable redaction pass strip personal data from text
before it reaches an LLM — and exactly where does it fail?

## Approach
- **Detectors** (`pii_redaction.py`): email, phone, SSN, credit card
  (Luhn-checked, so order numbers are rejected), IPv4 (octet-checked, so
  version strings are rejected), API keys, plus context-anchored date of
  birth ("date of birth …") and person name ("my name is / Dear / Mr. / Dr. /
  account holder …"). Overlapping spans resolved longest-first.
- **Three redaction strategies**: `mask` → `[EMAIL]` (irreversible, keeps the
  type signal for the model); `hash` → `[EMAIL:a1b2c3d4]` (salted SHA-256
  prefix — same person stays joinable across docs, value unrecoverable);
  `tokenize` → `<EMAIL_1>` with a reversible vault (support/debug round-trip).
- **Labeled evaluation**: 600 synthetic documents with 1,100 planted PII spans
  of known type/value, plus hard negatives (Luhn-failing order numbers,
  >255 "IP" build strings, non-DOB dates) and adversarial formats
  (obfuscated emails, unanchored names, space-separated SSNs).

## Results (real run, `results/summary.json`, reproduced byte-identically)
- Overall: **precision 1.00, recall 0.864, F1 0.927** (950 TP / 0 FP / 150 FN).
- Perfect on structured types: email (standard form), phone (incl. dotted),
  credit card, IP, API key, anchored DOB — zero false positives anywhere,
  thanks to the Luhn and octet gates rejecting the hard negatives.
- The 150 misses are exactly the three adversarial formats, 50 each:
  obfuscated email (`ava at example dot com`, email recall 0.833),
  unanchored person name (name recall 0.833), space-separated SSN
  (SSN recall 0.50). Those 150 values leak under all three strategies —
  redaction is only as good as detection.
- Tokenize round-trip verified: `restore(redact(text)) == text`.

Example:
```
before:   Hi, my name is Noah Sharma. You can reach me at noah.sharma95@example.com or 482-450-4657.
mask:     Hi, my name is [PERSON_NAME]. You can reach me at [EMAIL] or [PHONE].
hash:     Hi, my name is [PERSON_NAME:79d57ea4]. You can reach me at [EMAIL:8cbe7982] or [PHONE:7b03439d].
tokenize: Hi, my name is <PERSON_NAME_1>. You can reach me at <EMAIL_1> or <PHONE_1>.
```

## Honest limitations
Regex + anchors cannot catch unanchored names, obfuscated contacts, or
free-form addresses — that needs an NER model (e.g. Presidio/spaCy) as a
second layer, with this deterministic pass kept for structured identifiers
where precision matters most. Build note: the first run scored recall 0.76
because the name anchors were case-sensitive ("Dear/Mr./Dr." never matched);
fixed with a case-insensitive anchor + case-sensitive name group. A perfect
1.00 on the easy corpus was treated as a red flag, so adversarial formats
were added to get honest numbers.

## Run
```bash
python3 pii_redaction.py          # writes results/summary.json + data sample
python3 -m pytest tests -q        # 8 tests
```
