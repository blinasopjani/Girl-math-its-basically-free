"""The girl math rules engine.

One source of truth for the rules. The pipeline uses it to compute
"girl cost" vs "real cost", and the generator uses it to label data.
The web app mirrors the same logic in JavaScript.
"""
from __future__ import annotations

from dataclasses import dataclass

LABELS = [
    "under_five",      # under 5 is free
    "sale_savings",    # money saved on a sale counts as money earned
    "cash",            # cash is not real money
    "gift_card",       # gift card money was already spent
    "store_credit",    # store credit came from a return, so it is free
    "prepaid",         # paid months ago, so it is free today
    "return_income",   # returning something is income
    "split",           # you only pay your share
    "cost_per_use",    # price per use makes it basically free
]

FREE_PAYMENTS = {"cash", "gift_card", "store_credit", "prepaid"}
PAYMENTS = ["card"] + sorted(FREE_PAYMENTS)


@dataclass
class Purchase:
    price: float
    original_price: float = 0.0
    payment: str = "card"
    refund: float = 0.0
    split: int = 1
    uses: int = 1


def applicable_rules(p: Purchase) -> list[str]:
    """Return which girl math rules apply to a purchase."""
    share = p.price / max(1, p.split)
    rules = []
    if share < 5:
        rules.append("under_five")
    if p.original_price > p.price:
        rules.append("sale_savings")
    if p.payment in FREE_PAYMENTS:
        rules.append(p.payment)
    if p.refund > 0:
        rules.append("return_income")
    if p.split > 1:
        rules.append("split")
    if p.uses >= 10:
        rules.append("cost_per_use")
    return rules


def real_cost(p: Purchase) -> float:
    """Money that actually leaves you, net of any refund."""
    return round(p.price / max(1, p.split) - p.refund, 2)


def girl_cost(p: Purchase) -> float:
    """What the purchase costs in girl math. Negative means you 'made' money."""
    split = max(1, p.split)
    g = p.price / split
    if p.payment in FREE_PAYMENTS:
        g = 0.0
    if p.original_price > p.price:
        g -= (p.original_price - p.price) / split
    if p.refund > 0:
        g -= p.refund
    if 0 < g < 5:
        g = 0.0
    if g > 0 and p.uses >= 10 and (p.price / split) / p.uses < 1:
        g = 0.0  # under 1 per use is practically free
    return round(g, 2)
