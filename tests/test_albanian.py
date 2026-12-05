"""Albanian input is parsed in JavaScript (web/girlmath.js) with keyword rules."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

CASES = [
    ("bleva çizme për 90€ në vend të 140, pagova me para në dorë, do i vesh 60 herë",
     {"cash", "sale_savings", "cost_per_use"}, {"price": 90, "original_price": 140, "uses": 60}),
    ("darkë për 72 euro, e ndamë në 3, pagova me para në dorë", {"cash", "split"}, {"price": 72, "split": 3}),
    ("parfum me kartë dhuratë, ishte 85 tani 59", {"gift_card", "sale_savings"}, {"price": 59, "original_price": 85}),
    ("biletë koncerti 140, e pagova para dy muajsh", {"prepaid"}, {"price": 140}),
    ("bluzë për 35 por ktheva një fustan për 50", {"return_income"}, {"price": 35, "refund": 50}),
    ("çantë lëkure 220€, do e përdor çdo ditë", {"cost_per_use"}, {"price": 220, "uses": 365}),
    ("pica 24 euro mes 4 vetave", {"split"}, {"price": 24, "split": 4}),
]

SCRIPT = """
const g = require(process.argv[1]);
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(cases.map(t => ({sq: g.isAlbanian(t), rules: g.detectSQ(t), e: g.extractSQ(t)}))));
"""


def run(texts):
    out = subprocess.run(["node", "-e", SCRIPT, str(ROOT / "web/girlmath.js")], input=json.dumps(texts),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_albanian_rules_and_numbers():
    res = run([c[0] for c in CASES])
    for (text, rules, nums), r in zip(CASES, res):
        assert r["sq"], text
        assert set(r["rules"]) == rules, (text, r["rules"])
        for k, v in nums.items():
            assert r["e"][k] == v, (text, k, r["e"])


def test_english_is_not_mistaken_for_albanian():
    import pandas as pd
    texts = list(pd.read_csv(ROOT / "data/handwritten_test.csv", keep_default_na=False)["text"])
    texts += ["got boots for 90 instead of 140 paid cash", "dinner out for 64 euros, we split it 3 ways"]
    assert not any(r["sq"] for r in run(texts))
