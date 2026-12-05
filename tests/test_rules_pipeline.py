import pandas as pd

from girlmath.extract import extract
from girlmath.generate import generate
from girlmath.pipeline import parse_money, transform
from girlmath.rules import Purchase, applicable_rules, girl_cost, real_cost


def test_under_five_is_free():
    assert girl_cost(Purchase(4.5)) == 0
    assert "under_five" in applicable_rules(Purchase(4.5))


def test_sale_savings_counts_as_income():
    p = Purchase(price=50, original_price=120)  # saved 70 on a 50 purchase: "made" 20
    assert girl_cost(p) == -20
    assert real_cost(p) == 50


def test_cash_and_split():
    p = Purchase(price=64, payment="cash", split=2)
    assert girl_cost(p) == 0 and real_cost(p) == 32
    assert set(applicable_rules(p)) == {"cash", "split"}


def test_return_is_income():
    assert girl_cost(Purchase(price=35, refund=50)) == -15


def test_parse_money():
    assert parse_money("12,50") == 12.5
    assert parse_money("") is None and parse_money("abc") is None


def test_extract_examples():
    e = extract("got boots for €90 instead of 140, paid cash, will wear it like 60 times")
    assert (e["price"], e["original_price"], e["uses"]) == (90, 140, 60)
    e = extract("dinner out for 64,50 euros, we split it 3 ways")
    assert (e["price"], e["split"]) == (64.5, 3)
    e = extract("new top for 35 but I returned a dress for 50")
    assert (e["price"], e["refund"]) == (35, 50)


def test_pipeline_cleans_dirty_rows():
    raw = pd.DataFrame(generate(800, seed=1))
    df, rejected, stats = transform(raw)
    assert stats["duplicates"] > 0 and stats["rejected"] > 0
    assert df["purchase_id"].is_unique
    assert (df["price"] > 0).all()
    assert set(df["payment"]) <= {"card", "cash", "gift_card", "store_credit", "prepaid"}
    assert stats["raw_rows"] == stats["duplicates"] + stats["rejected"] + stats["loaded"]
