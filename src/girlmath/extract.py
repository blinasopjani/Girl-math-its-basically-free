"""Pull numbers out of a casual purchase description.

The classifier decides WHICH girl math rules a sentence mentions. Numeric
facts (price, sale price, refund, how many people, how many uses) are
pulled out here with clause-level patterns, because a bag-of-words model
cannot reason about thresholds like "under 5".

The web app has a JavaScript port of this file; keep the two in sync.
"""
from __future__ import annotations

import re

NUM = r"(\d+(?:[.,]\d{1,2})?)"
CLAUSE_SPLIT = re.compile(r",(?!\d)\s*|\s+and\s+|\s+but\s+")  # "6,50" is a decimal, not a clause break
NOT_MONEY_AFTER = re.compile(r"^\s*(?:%|x\b|times|wears|ways|of us|friends?|people)")

SALE = re.compile(r"instead of|down from|originally|reduced from|marked down|on sale from|"
                  r"it was|\bwas\b.*before|% off|before\b|clearance|discount")
RETURN = re.compile(r"return|refund|sent back|sent the")
SPLIT = re.compile(r"split|halves|50/50|between|of us|shared|friends?")
USES = re.compile(r"times|wears|every day|daily|every night|use it|wear it")
WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def money_in(clause: str) -> float | None:
    """First number in a clause that is not a percent, a count or a 'N ways'."""
    for m in re.finditer(NUM, clause):
        if NOT_MONEY_AFTER.match(clause[m.end():]):
            continue
        return _num(m.group(1))
    return None


def extract(text: str) -> dict:
    t = re.sub(r"[()]", " ", text.lower())
    for w, n in WORDS.items():
        t = re.sub(rf"\b{w}\b", str(n), t)
    out = {"price": None, "original_price": 0.0, "refund": 0.0, "split": 1, "uses": 1}
    # "was 90 now 25" / "from 80 to 55": both numbers in one phrase
    m = re.search(rf"(?:was|from)\s*€?\s*{NUM}\s*(?:€|euros?|eur)?,?\s*(?:now|to)\s*€?\s*{NUM}", t)
    if m:
        out["original_price"], out["price"] = _num(m.group(1)), _num(m.group(2))
        t = t[:m.start()] + t[m.end():]
    clauses = [c for c in CLAUSE_SPLIT.split(t) if c and c.strip()]

    for c in clauses:
        if RETURN.search(c):
            v = money_in(c)
            if v and not out["refund"]:
                out["refund"] = v
        elif SALE.search(c) and out["price"] is None and (k := SALE.search(c)).start() > 0:
            # "spent 40 on a lipstick down from 53": price before the keyword, original after
            before, after = c[:k.start()], c[k.start():]
            out["price"] = money_in(before)
            v = money_in(after)
            if v:
                out["original_price"] = v
        elif SALE.search(c) and out["price"] is not None:
            m = re.search(r"(\d+)\s*% off", c)
            v = money_in(c)
            if v:
                out["original_price"] = v
            elif m and out["price"]:
                out["original_price"] = round(out["price"] / (1 - int(m.group(1)) / 100), 2)
        elif USES.search(c) and re.search(r"times|wears|every|daily|use|wear", c):
            m = re.search(r"(\d+)\s*(?:times|wears|x\b)", c)
            if m:
                out["uses"] = int(m.group(1))
            elif re.search(r"every day|daily|every night|every single day", c):
                out["uses"] = 365
        if SPLIT.search(c) and not RETURN.search(c):
            m = (re.search(r"(\d+) ways", c) or re.search(r"between (?:the )?(\d+)", c)
                 or re.search(r"(\d+) of us", c))
            if m:
                out["split"] = int(m.group(1))
            elif (m := re.search(r"with (\d+) friends?", c)):
                out["split"] = int(m.group(1)) + 1
            elif re.search(r"halves|50/50|split with my|sister and i|and i split", c):
                out["split"] = 2
        if out["price"] is None and not RETURN.search(c) and not SALE.search(c):
            v = money_in(c)
            if v is not None:
                out["price"] = v

    # "was 120 but I got them for 60": the sale clause came first
    if out["price"] is None:
        for c in clauses:
            if not RETURN.search(c):
                v = money_in(c)
                if v is not None:
                    out["price"] = v
                    break
    if out["original_price"] and out["price"] is not None and out["original_price"] < out["price"]:
        out["original_price"], out["price"] = out["price"], out["original_price"]
    return out
