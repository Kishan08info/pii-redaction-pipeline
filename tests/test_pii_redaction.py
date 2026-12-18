import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from pii_redaction import detect, Redactor, generate, evaluate, _luhn_ok

def kinds(t): return {s.kind for s in detect(t)}
def test_email_phone(): assert kinds("a b@c.com 415-555-0132") == {"EMAIL","PHONE"}
def test_card_luhn_gate():
    assert "CREDIT_CARD" in kinds("card 4111-1111-1111-1111")
    assert "CREDIT_CARD" not in kinds("order 1234-5678-9012-3456")
def test_ip_octet_gate(): assert "IP_ADDRESS" not in kinds("build 300.400.500.600")
def test_dob_needs_anchor(): assert "DATE_OF_BIRTH" not in kinds("meeting 2026-01-15")
def test_mask_leaks_nothing():
    out,_ = Redactor("mask").redact("mail a@b.com ssn 123-45-6789")
    assert "a@b.com" not in out and "123-45-6789" not in out
def test_hash_joinable():
    r=Redactor("hash"); a,_=r.redact("a@b.com"); b,_=r.redact("a@b.com")
    assert a==b and "a@b.com" not in a
def test_tokenize_round_trip():
    r=Redactor("tokenize"); t="Dear Ava Kim, mail ava@example.com"
    out,_=r.redact(t); assert r.restore(out)==t
def test_corpus_metrics():
    s=evaluate(generate())
    assert s["overall"]["precision_recall_f1"][0]==1.0
    assert s["overall"]["fn"]==150  # obfuscated email, unanchored name, spaced SSN
