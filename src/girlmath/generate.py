"""Generate a synthetic, labeled girl math dataset.

Each row is one purchase by a simulated shopper in 2026, with structured
fields, a natural-language description ("got boots for 90 instead of 140,
paid cash lol") and the girl math rules that apply.

A small share of rows is deliberately dirtied (duplicates, missing or
negative prices, comma decimals, inconsistent payment spelling, mixed
timestamp formats) so the pipeline has real cleaning to do.

Usage: python -m girlmath.generate --rows 6000 --out data/raw/purchases.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from girlmath.rules import Purchase, applicable_rules

CATALOG = {
    # category: (items, price range, typical uses for cost-per-use, chance of being prepaid)
    "clothes": (["boots", "a denim jacket", "jeans", "a wool coat", "a little black dress", "sneakers",
                 "a blazer", "a knit sweater", "a leather belt", "sandals"], (15, 220), (10, 120), 0.0),
    "bags": (["a tote bag", "a crossbody bag", "a backpack", "a leather handbag", "a mini bag"],
             (20, 400), (30, 300), 0.0),
    "beauty": (["a serum", "a lipstick", "a moisturizer", "a perfume", "a hair mask", "an eyeshadow palette",
                "sunscreen", "a mascara"], (6, 140), (20, 200), 0.0),
    "food_drink": (["an iced latte", "a croissant", "a matcha", "bubble tea", "a smoothie", "a sandwich",
                    "a slice of cake", "a burek"], (1.5, 12), (1, 1), 0.0),
    "dining": (["dinner out", "sushi", "brunch", "pizza night", "cocktails"], (18, 160), (1, 1), 0.0),
    "events": (["a concert ticket", "festival passes", "theatre tickets", "a comedy show ticket"],
               (25, 260), (1, 1), 0.7),
    "travel": (["a weekend flight", "a hotel night", "an Airbnb", "train tickets", "a spa day"],
               (40, 600), (1, 1), 0.6),
    "home": (["a candle", "a throw blanket", "a plant", "fairy lights", "a ceramic mug", "bed sheets"],
             (4, 90), (10, 300), 0.0),
    "tech": (["headphones", "a phone case", "a smartwatch", "a portable charger", "a kindle"],
             (12, 350), (50, 500), 0.0),
}
CATEGORY_WEIGHTS = {"clothes": 22, "bags": 6, "beauty": 14, "food_drink": 20, "dining": 10,
                    "events": 7, "travel": 5, "home": 9, "tech": 7}
RETURN_ITEMS = ["a top", "some shoes", "a dress", "a jacket", "a bag", "jeans", "a skirt", "a hoodie"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October"]
FILLERS = ["", "", "", "", " lol", " no regrets", " it's fine", " totally worth it", " basically free right",
           " don't judge", " haha"]


def money(x: float, rng: random.Random) -> str:
    whole = abs(x - round(x)) < 1e-9
    num = f"{x:.0f}" if whole else f"{x:.2f}"
    style = rng.random()
    if style < 0.40:
        return f"€{num}"
    if style < 0.55:
        return f"{num}€"
    if style < 0.75:
        return f"{num.replace('.', ',')} euros"
    if style < 0.88:
        return f"{num} eur"
    return num


def round_price(x: float, rng: random.Random) -> float:
    if x < 10:
        return round(x * 2) / 2 if rng.random() < 0.5 else round(x, 2)
    r = rng.random()
    if r < 0.45:
        return float(round(x))
    if r < 0.75:
        return round(x) - 0.01
    return float(round(x / 5) * 5)


def make_purchase(rng: random.Random, category: str) -> tuple[Purchase, dict]:
    items, (lo, hi), (ulo, uhi), p_prepaid = CATALOG[category]
    item = rng.choice(items)
    price = round_price(rng.uniform(lo, hi) if rng.random() < 0.5 else rng.triangular(lo, hi, lo), rng)
    price = max(price, 1.0)

    original = 0.0
    if category not in ("food_drink", "dining") and rng.random() < 0.35:
        original = float(round(price / rng.choice([0.5, 0.6, 0.7, 0.75, 0.8, 0.9])))
        if original <= price:
            original = 0.0

    if rng.random() < p_prepaid:
        payment = "prepaid"
    else:
        payment = rng.choices(["card", "cash", "gift_card", "store_credit"], weights=[62, 20, 10, 8])[0]

    refund = 0.0
    if category in ("clothes", "bags", "beauty", "tech", "home") and rng.random() < 0.15:
        refund = float(round(rng.uniform(10, 90)))

    split = 1
    if category in ("dining", "events", "travel", "food_drink", "home") and rng.random() < 0.40:
        split = rng.choice([2, 2, 2, 3, 4, 5])

    uses = 1
    if uhi > 1 and rng.random() < 0.55:
        uses = rng.randint(max(10, ulo), uhi)

    p = Purchase(price, original, payment, refund, split, uses)
    return p, {"item": item, "category": category}


def describe(p: Purchase, item: str, rng: random.Random) -> str:
    """Turn a purchase into a casual sentence someone might type."""
    m = lambda x: money(x, rng)  # noqa: E731
    base = rng.choice([
        f"bought {item} for {m(p.price)}", f"got {item} for {m(p.price)}", f"{item} was {m(p.price)}",
        f"just grabbed {item} ({m(p.price)})", f"treated myself to {item} for {m(p.price)}",
        f"spent {m(p.price)} on {item}", f"picked up {item}, {m(p.price)}", f"{item} for {m(p.price)}",
    ])
    clauses = []
    if p.original_price > p.price:
        pct = round(100 * (1 - p.price / p.original_price))
        clauses.append(rng.choice([
            f"instead of {m(p.original_price)}", f"down from {m(p.original_price)}",
            f"it was {m(p.original_price)} before", f"on sale from {m(p.original_price)}",
            f"{pct}% off, was {m(p.original_price)}", f"originally {m(p.original_price)}",
            f"marked down from {m(p.original_price)}",
        ]))
    pay = {
        "cash": ["paid cash", "used cash", "with the cash in my wallet", "paid in cash", "cash only"],
        "gift_card": ["with a gift card", "used my birthday gift card", "paid with the voucher",
                      "on a gift card", "gift card covered it"],
        "store_credit": ["used store credit", "with my store credit", "paid with credit from my last return",
                         "store credit covered it"],
        "prepaid": [f"paid for it back in {rng.choice(MONTHS)}", "already paid months ago",
                    f"booked it in {rng.choice(MONTHS)}", "it was prepaid", "paid ages ago"],
        "card": ["", "", "", "on my card", "tapped my card", "paid by card"],
    }[p.payment]
    c = rng.choice(pay)
    if c:
        clauses.append(c)
    if p.refund > 0:
        ri = rng.choice(RETURN_ITEMS)
        clauses.append(rng.choice([
            f"but I returned {ri} for {m(p.refund)}", f"and returning {ri} gets me {m(p.refund)} back",
            f"after returning {ri} ({m(p.refund)})", f"sent back {ri} worth {m(p.refund)}",
            f"refund of {m(p.refund)} for {ri} coming",
        ]))
    if p.split > 1:
        n = p.split
        opts = [f"split it {n} ways", f"splitting between {n} of us", f"we split it {n} ways",
                f"shared the bill with {n - 1} friend{'s' if n > 2 else ''}"]
        if n == 2:
            opts += ["going halves with my sister", "split with my bf", "we went 50/50"]
        clauses.append(rng.choice(opts))
    if p.uses >= 10:
        u = p.uses
        opts = [f"gonna use it {u} times", f"will wear it like {u} times", f"{u} wears easy",
                f"I'll use it at least {u} times"]
        if u >= 200:
            opts += ["I'll use it every day", "daily use for a year"]
        clauses.append(rng.choice(opts))

    rng.shuffle(clauses)
    text = base
    for i, cl in enumerate(clauses):
        text += rng.choice([", ", " and ", ", "]) + cl if i else rng.choice([", ", " ", ", "]) + cl
    text += rng.choice(FILLERS)
    if rng.random() < 0.3:
        text = text[0].upper() + text[1:]
    return text


def dirty(row: dict, rng: random.Random) -> dict:
    """Write raw fields the way a messy source system might."""
    r = dict(row)
    price = r.pop("price")
    r["price_raw"] = f"{price:.2f}".replace(".", ",") if rng.random() < 0.15 else f"{price:.2f}"
    orig = r.pop("original_price")
    r["original_price_raw"] = "" if orig == 0 else f"{orig:.2f}"
    pay = r.pop("payment")
    variants = {"gift_card": ["gift_card", "Gift Card", "GIFT-CARD", "giftcard"],
                "store_credit": ["store_credit", "Store Credit", "store-credit"],
                "cash": ["cash", "Cash", "CASH"], "card": ["card", "Card", "debit card", "CARD"],
                "prepaid": ["prepaid", "Prepaid", "pre-paid"]}
    r["payment_raw"] = rng.choice(variants[pay]) if rng.random() < 0.3 else pay
    if rng.random() < 0.2:
        r["ts"] = datetime.fromisoformat(r["ts"]).strftime("%d/%m/%Y %H:%M")
    roll = rng.random()
    if roll < 0.02:
        r["price_raw"] = ""
    elif roll < 0.03:
        r["price_raw"] = "-" + r["price_raw"]
    return r


def generate(n_rows: int, seed: int = 42, n_shoppers: int = 250) -> list[dict]:
    rng = random.Random(seed)
    cats, weights = zip(*CATEGORY_WEIGHTS.items())
    start = datetime(2026, 1, 1)
    rows = []
    for i in range(n_rows):
        category = rng.choices(cats, weights=weights)[0]
        p, meta = make_purchase(rng, category)
        ts = start + timedelta(days=rng.uniform(0, 333), hours=rng.uniform(8, 22))
        clean = {
            "purchase_id": f"P{i:06d}",
            "shopper_id": f"S{rng.randint(1, n_shoppers):04d}",
            "ts": ts.replace(microsecond=0, minute=ts.minute).isoformat(timespec="minutes"),
            **meta,
            "price": p.price, "original_price": p.original_price, "payment": p.payment,
            "refund": p.refund, "split": p.split, "uses": p.uses,
            "text": describe(p, meta["item"], rng),
            "labels": applicable_rules(p),
        }
        rows.append(dirty(clean, rng))
    # duplicates, as if the export ran twice for some rows
    rows += [dict(r) for r in rng.sample(rows, k=int(n_rows * 0.03))]
    rng.shuffle(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/raw/purchases.jsonl")
    a = ap.parse_args()
    rows = generate(a.rows, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} raw rows to {out}")


if __name__ == "__main__":
    main()
