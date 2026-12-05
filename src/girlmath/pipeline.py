"""ETL pipeline: raw JSONL -> cleaned SQLite warehouse -> analytics exports.

Extract   read data/raw/purchases.jsonl
Transform deduplicate, parse prices and timestamps, normalise payment
          methods, reject bad rows (with a reason), apply the rules engine
Load      SQLite tables + SQL views in data/girlmath.db
Export    data/processed/training.csv for the model,
          web/data/insights.json for the dashboard

Usage: python -m girlmath.pipeline
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from girlmath.rules import Purchase, applicable_rules, girl_cost, real_cost

RAW = Path("data/raw/purchases.jsonl")
DB = Path("data/girlmath.db")
TRAINING = Path("data/processed/training.csv")
INSIGHTS = Path("web/data/insights.json")

PAYMENT_MAP = {
    "card": "card", "debit card": "card",
    "cash": "cash",
    "gift_card": "gift_card", "gift card": "gift_card", "gift-card": "gift_card", "giftcard": "gift_card",
    "store_credit": "store_credit", "store credit": "store_credit", "store-credit": "store_credit",
    "prepaid": "prepaid", "pre-paid": "prepaid",
}

SCHEMA = """
DROP TABLE IF EXISTS purchases;
DROP TABLE IF EXISTS purchase_rules;
DROP TABLE IF EXISTS rejected_rows;
CREATE TABLE purchases (
    purchase_id TEXT PRIMARY KEY, shopper_id TEXT NOT NULL, ts TEXT NOT NULL, month TEXT NOT NULL,
    item TEXT, category TEXT, price REAL NOT NULL, original_price REAL, payment TEXT NOT NULL,
    refund REAL, split INTEGER, uses INTEGER, text TEXT,
    real_cost REAL NOT NULL, girl_cost REAL NOT NULL
);
CREATE TABLE purchase_rules (purchase_id TEXT REFERENCES purchases(purchase_id), rule TEXT NOT NULL);
CREATE TABLE rejected_rows (purchase_id TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS pipeline_runs (run_at TEXT, raw_rows INT, duplicates INT, rejected INT, loaded INT);

DROP VIEW IF EXISTS v_monthly;
CREATE VIEW v_monthly AS
SELECT month, COUNT(*) AS purchases, ROUND(SUM(real_cost), 2) AS real_spend,
       ROUND(SUM(MAX(girl_cost, 0)), 2) AS girl_spend
FROM purchases GROUP BY month ORDER BY month;

DROP VIEW IF EXISTS v_category;
CREATE VIEW v_category AS
SELECT category, COUNT(*) AS purchases, ROUND(SUM(real_cost), 2) AS real_spend,
       ROUND(SUM(MAX(girl_cost, 0)), 2) AS girl_spend,
       ROUND(AVG(girl_cost <= 0) * 100, 1) AS pct_free
FROM purchases GROUP BY category ORDER BY real_spend DESC;

DROP VIEW IF EXISTS v_rules;
CREATE VIEW v_rules AS
SELECT r.rule, COUNT(*) AS purchases, ROUND(SUM(p.real_cost), 2) AS real_spend
FROM purchase_rules r JOIN purchases p USING (purchase_id)
GROUP BY r.rule ORDER BY purchases DESC;

DROP VIEW IF EXISTS v_payment;
CREATE VIEW v_payment AS
SELECT payment, COUNT(*) AS purchases, ROUND(SUM(real_cost), 2) AS real_spend
FROM purchases GROUP BY payment ORDER BY real_spend DESC;
"""


def parse_money(s) -> float | None:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return None
    s = str(s).strip().replace(",", ".")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_ts(s: str) -> datetime | None:
    for fmt in ("%Y-%m-%dT%H:%M", "%d/%m/%Y %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except (ValueError, TypeError):
            pass
    return None


def transform(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    stats = {"raw_rows": len(raw)}
    df = raw.drop_duplicates(subset="purchase_id", keep="first").copy()
    stats["duplicates"] = stats["raw_rows"] - len(df)

    df["price"] = df["price_raw"].map(parse_money)
    df["original_price"] = df["original_price_raw"].map(parse_money).fillna(0.0)
    df["payment"] = df["payment_raw"].str.strip().str.lower().map(PAYMENT_MAP)
    df["ts_parsed"] = df["ts"].map(parse_ts)

    reasons = pd.Series("", index=df.index)
    reasons[df["price"].isna()] = "missing price"
    reasons[(reasons == "") & (df["price"] <= 0)] = "non-positive price"
    reasons[(reasons == "") & df["payment"].isna()] = "unknown payment method"
    reasons[(reasons == "") & df["ts_parsed"].isna()] = "bad timestamp"
    rejected = df.loc[reasons != "", ["purchase_id"]].assign(reason=reasons[reasons != ""])
    df = df.loc[reasons == ""].copy()
    stats["rejected"] = len(rejected)

    df["ts"] = df["ts_parsed"].map(lambda d: d.isoformat(timespec="minutes"))
    df["month"] = df["ts_parsed"].map(lambda d: d.strftime("%Y-%m"))
    purchases = [Purchase(r.price, r.original_price, r.payment, r.refund, int(r.split), int(r.uses))
                 for r in df.itertuples()]
    df["real_cost"] = [real_cost(p) for p in purchases]
    df["girl_cost"] = [girl_cost(p) for p in purchases]
    df["rules"] = [applicable_rules(p) for p in purchases]

    # data-quality check: the rules engine must agree with the labels shipped in the raw data
    mismatch = (df["rules"].map(sorted) != df["labels"].map(sorted)).sum()
    if mismatch:
        raise ValueError(f"{mismatch} rows where recomputed rules differ from raw labels")
    stats["loaded"] = len(df)
    return df, rejected, stats


def load(df: pd.DataFrame, rejected: pd.DataFrame, stats: dict, db: Path = DB) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    cols = ["purchase_id", "shopper_id", "ts", "month", "item", "category", "price", "original_price",
            "payment", "refund", "split", "uses", "text", "real_cost", "girl_cost"]
    rules = df[["purchase_id", "rules"]].explode("rules").dropna().rename(columns={"rules": "rule"})
    with sqlite3.connect(db) as con:
        con.executescript(SCHEMA)
        df[cols].to_sql("purchases", con, if_exists="append", index=False)
        rules.to_sql("purchase_rules", con, if_exists="append", index=False)
        rejected.to_sql("rejected_rows", con, if_exists="append", index=False)
        con.execute("INSERT INTO pipeline_runs VALUES (?,?,?,?,?)",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"), stats["raw_rows"],
                     stats["duplicates"], stats["rejected"], stats["loaded"]))


def export(df: pd.DataFrame, stats: dict, db: Path = DB) -> None:
    TRAINING.parent.mkdir(parents=True, exist_ok=True)
    out = df[["purchase_id", "text"]].assign(labels=df["rules"].map("|".join))
    out.to_csv(TRAINING, index=False)

    with sqlite3.connect(db) as con:
        q = lambda sql: pd.read_sql(sql, con).to_dict(orient="records")  # noqa: E731
        totals = pd.read_sql(
            "SELECT COUNT(*) n, ROUND(SUM(real_cost),2) real_spend, ROUND(SUM(MAX(girl_cost,0)),2) girl_spend, "
            "ROUND(AVG(girl_cost<=0)*100,1) pct_free, COUNT(DISTINCT shopper_id) shoppers FROM purchases", con
        ).iloc[0].to_dict()
        insights = {
            "generated": datetime.now(timezone.utc).date().isoformat(),
            "pipeline": stats,
            "totals": totals,
            "monthly": q("SELECT * FROM v_monthly"),
            "category": q("SELECT * FROM v_category"),
            "rules": q("SELECT * FROM v_rules"),
            "payment": q("SELECT * FROM v_payment"),
            "rejected": q("SELECT reason, COUNT(*) n FROM rejected_rows GROUP BY reason ORDER BY n DESC"),
        }
    INSIGHTS.parent.mkdir(parents=True, exist_ok=True)
    INSIGHTS.write_text(json.dumps(insights, indent=1, default=float), encoding="utf-8")


def main() -> None:
    raw = pd.read_json(RAW, lines=True, dtype={"price_raw": str, "original_price_raw": str})
    df, rejected, stats = transform(raw)
    load(df, rejected, stats)
    export(df, stats)
    print(json.dumps(stats))
    print(f"loaded {DB}, wrote {TRAINING} and {INSIGHTS}")


if __name__ == "__main__":
    main()
