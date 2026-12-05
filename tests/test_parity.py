"""The browser (web/girlmath.js) must agree with Python on extraction, rules and predictions."""
import json
import shutil
import subprocess
from pathlib import Path

import joblib
import pandas as pd
import pytest

from girlmath.extract import extract
from girlmath.rules import Purchase, girl_cost

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

NODE = """
const gm = require(process.argv[1]); const fs = require('fs');
const model = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const texts = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify(texts.map(t => {
  const e = gm.extract(t);
  const pred = gm.predict(model, t).filter(p => p.on).map(p => p.label);
  return {e, pred, probs: gm.predict(model, t).map(p => p.prob)};
})));
"""


def sample_texts(n=300):
    df = pd.read_csv(ROOT / "data/processed/training.csv", keep_default_na=False).sample(n, random_state=3)
    hw = pd.read_csv(ROOT / "data/handwritten_test.csv", keep_default_na=False)
    return list(df["text"]) + list(hw["text"])


def run_node(texts):
    res = subprocess.run(["node", "-e", NODE, str(ROOT / "web/girlmath.js"), str(ROOT / "web/data/model.json")],
                         input=json.dumps(texts), capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_js_matches_python():
    texts = sample_texts()
    js = run_node(texts)
    model = joblib.load(ROOT / "models/classifier.joblib")
    labels = json.loads((ROOT / "web/data/model.json").read_text())["labels"]
    py_probs = model.predict_proba(texts)
    for t, j, pp in zip(texts, js, py_probs):
        e = extract(t)
        assert j["e"] == {**e, "price": e["price"]}, t
        for a, b in zip(j["probs"], pp):
            assert abs(a - b) < 2e-3, (t, labels)


def test_girl_cost_matches_js():
    cases = [Purchase(89.99, 140, "card", 0, 1, 60), Purchase(4.6), Purchase(120, 0, "prepaid"),
             Purchase(35, 0, "card", 50, 1, 10), Purchase(64, 0, "cash", 0, 2, 1), Purchase(300, 0, "card", 0, 1, 500)]
    script = ("const gm=require(process.argv[1]);const c=JSON.parse(require('fs').readFileSync(0,'utf8'));"
              "console.log(JSON.stringify(c.map(p=>gm.girlCost(p))))")
    payload = [dict(price=p.price, original_price=p.original_price, payment=p.payment, refund=p.refund,
                    split=p.split, uses=p.uses) for p in cases]
    out = subprocess.run(["node", "-e", script, str(ROOT / "web/girlmath.js")], input=json.dumps(payload),
                         capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [girl_cost(p) for p in cases]
