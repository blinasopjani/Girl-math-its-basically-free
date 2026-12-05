/* Girl Math, browser side.
 * JavaScript ports of src/girlmath/rules.py, src/girlmath/extract.py and the
 * TF-IDF + logistic regression inference for web/data/model.json.
 * tests/test_parity.py checks that these give the same answers as Python. */
(function (root) {
  const FREE = new Set(["cash", "gift_card", "store_credit", "prepaid"]);

  function applicableRules(p) {
    const split = Math.max(1, p.split), share = p.price / split, r = [];
    if (share < 5) r.push("under_five");
    if (p.original_price > p.price) r.push("sale_savings");
    if (FREE.has(p.payment)) r.push(p.payment);
    if (p.refund > 0) r.push("return_income");
    if (split > 1) r.push("split");
    if (p.uses >= 10) r.push("cost_per_use");
    return r;
  }
  const r2 = x => Math.round(x * 100) / 100;
  function realCost(p) { return r2(p.price / Math.max(1, p.split) - p.refund); }
  function girlCost(p) {
    const split = Math.max(1, p.split);
    let g = p.price / split;
    if (FREE.has(p.payment)) g = 0;
    if (p.original_price > p.price) g -= (p.original_price - p.price) / split;
    if (p.refund > 0) g -= p.refund;
    if (g > 0 && g < 5) g = 0;
    if (g > 0 && p.uses >= 10 && (p.price / split) / p.uses < 1) g = 0;
    return r2(g);
  }

  /* ---- number extractor ---- */
  const NUM = /(\d+(?:[.,]\d{1,2})?)/g;
  const CLAUSE_SPLIT = /,(?!\d)\s*|\s+and\s+|\s+but\s+/;
  const NOT_MONEY_AFTER = /^\s*(?:%|x\b|times|wears|ways|of us|friends?|people)/;
  const SALE = /instead of|down from|originally|reduced from|marked down|on sale from|it was|\bwas\b.*before|% off|before\b|clearance|discount/;
  const RETURN = /return|refund|sent back|sent the/;
  const SPLIT = /split|halves|50\/50|between|of us|shared|friends?/;
  const USES = /times|wears|every day|daily|every night|use it|wear it/;
  const WORDS = { two: 2, three: 3, four: 4, five: 5, six: 6 };
  const num = s => parseFloat(s.replace(",", "."));

  function moneyIn(c) {
    for (const m of c.matchAll(NUM)) {
      if (NOT_MONEY_AFTER.test(c.slice(m.index + m[0].length))) continue;
      return num(m[1]);
    }
    return null;
  }

  function extract(text) {
    let t = text.toLowerCase().replace(/[()]/g, " ");
    for (const [w, n] of Object.entries(WORDS)) t = t.replace(new RegExp(`\\b${w}\\b`, "g"), String(n));
    const out = { price: null, original_price: 0, refund: 0, split: 1, uses: 1 };
    const wn = t.match(/(?:was|from)\s*€?\s*(\d+(?:[.,]\d{1,2})?)\s*(?:€|euros?|eur)?,?\s*(?:now|to)\s*€?\s*(\d+(?:[.,]\d{1,2})?)/);
    if (wn) {
      out.original_price = num(wn[1]); out.price = num(wn[2]);
      t = t.slice(0, wn.index) + t.slice(wn.index + wn[0].length);
    }
    const clauses = t.split(CLAUSE_SPLIT).filter(c => c && c.trim());
    for (const c of clauses) {
      const k = c.match(SALE);
      if (RETURN.test(c)) {
        const v = moneyIn(c);
        if (v && !out.refund) out.refund = v;
      } else if (k && out.price === null && k.index > 0) {
        out.price = moneyIn(c.slice(0, k.index));
        const v = moneyIn(c.slice(k.index));
        if (v) out.original_price = v;
      } else if (k && out.price !== null) {
        const m = c.match(/(\d+)\s*% off/), v = moneyIn(c);
        if (v) out.original_price = v;
        else if (m && out.price) out.original_price = r2(out.price / (1 - parseInt(m[1]) / 100));
      } else if (USES.test(c) && /times|wears|every|daily|use|wear/.test(c)) {
        const m = c.match(/(\d+)\s*(?:times|wears|x\b)/);
        if (m) out.uses = parseInt(m[1]);
        else if (/every day|daily|every night|every single day/.test(c)) out.uses = 365;
      }
      if (SPLIT.test(c) && !RETURN.test(c)) {
        const m = c.match(/(\d+) ways/) || c.match(/between (?:the )?(\d+)/) || c.match(/(\d+) of us/);
        let f;
        if (m) out.split = parseInt(m[1]);
        else if ((f = c.match(/with (\d+) friends?/))) out.split = parseInt(f[1]) + 1;
        else if (/halves|50\/50|split with my|sister and i|and i split/.test(c)) out.split = 2;
      }
      if (out.price === null && !RETURN.test(c) && !SALE.test(c)) {
        const v = moneyIn(c);
        if (v !== null) out.price = v;
      }
    }
    if (out.price === null) {
      for (const c of clauses) {
        if (RETURN.test(c)) continue;
        const v = moneyIn(c);
        if (v !== null) { out.price = v; break; }
      }
    }
    if (out.original_price && out.price !== null && out.original_price < out.price)
      [out.original_price, out.price] = [out.price, out.original_price];
    return out;
  }

  /* ---- classifier inference (matches sklearn TfidfVectorizer + LogisticRegression) ---- */
  function tokens(text) {
    return text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [];
  }
  function predict(model, text) {
    const tok = tokens(text), [lo, hi] = model.ngram_range, counts = new Map();
    for (let n = lo; n <= hi; n++)
      for (let i = 0; i + n <= tok.length; i++) {
        const j = model.vocab[tok.slice(i, i + n).join(" ")];
        if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
      }
    const w = new Map();
    let norm = 0;
    for (const [j, c] of counts) { const v = (1 + Math.log(c)) * model.idf[j]; w.set(j, v); norm += v * v; }
    norm = Math.sqrt(norm) || 1;
    return model.labels.map((label, k) => {
      let z = model.intercept[k];
      for (const [j, v] of w) z += model.coef[k][j] * v / norm;
      const prob = 1 / (1 + Math.exp(-z));
      return { label, prob, on: prob >= model.threshold };
    });
  }

  /* ---- Albanian input ----
   * The classifier was trained on English text, so Albanian sentences are read
   * with keyword rules and an Albanian number extractor instead. */
  const fold = s => s.toLowerCase().replace(/ë/g, "e").replace(/ç/g, "c");
  const SQ_RULES = {
    cash: /para ne dor|me para te gatshme|\bkesh\b|\bcash\b/,
    gift_card: /karte dhurat|kartele dhurat|vauc|voucher|kupon dhurat/,
    store_credit: /kredit (te |ne )?dyqan/,
    prepaid: /pagova (para|me heret|muaj)|para (disa |nje |\d+ )?muaj|e rezervova|e pagova ne (janar|shkurt|mars|prill|maj|qershor|korrik|gusht|shtator|tetor|nentor|dhjetor)|paguar me heret|parapag/,
    sale_savings: /ne vend te|zbritje|\bulje|me ulje|ishte \d|nga \d+[.,]?\d*\s*(€|euro)?\s*ne \d|ofert|origjinal/,
    return_income: /kthev|\bkthim|rimburs|e ktheva/,
    split: /e ndam|e ndava|\bndam|gjysm|\bmes \d|\d+ (veta|vete|shoqe|shoke|shok)\b|me \d+ shoq/,
    cost_per_use: /\d+ here\b|cdo dit|perdor|do ta vesh|do i vesh|veshj/,
  };
  const SQ_WORDS = /\b(bleva|pagova|ktheva|ndame|ndava|ishte|dhe|nje|mes|vetave|veta|shoqe|shoke|kafe|fustan|kepuce|cante|darke|pica|tani|muaj|muajsh|zbritje|falas|kesh|makiato|valla|bre|meritoj|pare)\b/g;

  function isAlbanian(text) {
    const f = fold(text);
    if (/[ëç]/i.test(text)) return true;
    return (f.match(SQ_WORDS) || []).length >= 1;
  }

  function detectSQ(text) {
    const f = fold(text);
    return Object.keys(SQ_RULES).filter(k => SQ_RULES[k].test(f));
  }

  function extractSQ(text) {
    const f = fold(text).replace(/[()]/g, " ");
    const out = { price: null, original_price: 0, refund: 0, split: 1, uses: 1 };
    const N = "(\\d+(?:[.,]\\d{1,2})?)";
    const fromTo = f.match(new RegExp(`(?:nga|ishte)\\s*€?\\s*${N}\\s*(?:€|euro)?,?\\s*(?:ne|tani|sot)\\s*€?\\s*${N}`));
    let t = f;
    if (fromTo) { out.original_price = num(fromTo[1]); out.price = num(fromTo[2]); t = f.replace(fromTo[0], " "); }
    const clauses = t.split(/,(?!\d)\s*|\s+dhe\s+|\s+por\s+|\s+po\s+/).filter(c => c.trim());
    const moneyAt = c => {
      for (const m of c.matchAll(/(\d+(?:[.,]\d{1,2})?)/g)) {
        if (/^\s*(%|here|veta|vete|shoqe|shoke|shok|muaj|dit)/.test(c.slice(m.index + m[0].length))) continue;
        return num(m[1]);
      }
      return null;
    };
    for (const c of clauses) {
      if (/kthev|kthim|rimburs/.test(c)) { const v = moneyAt(c); if (v && !out.refund) out.refund = v; continue; }
      const k = c.match(/ne vend te|ishte|origjinal|zbritje nga/);
      if (k) {
        const before = moneyAt(c.slice(0, k.index)), after = moneyAt(c.slice(k.index));
        if (before !== null && out.price === null) out.price = before;
        if (after) out.original_price = after;
      }
      let m;
      if ((m = c.match(/(\d+)\s*here\b/))) out.uses = parseInt(m[1]);
      else if (/cdo dit/.test(c)) out.uses = 365;
      if ((m = c.match(/ne (\d+)\b(?!\s*(€|euro|here))/)) && /ndam|ndava/.test(c)) out.split = parseInt(m[1]);
      else if ((m = c.match(/mes (\d+)/) || c.match(/(\d+) (veta|vete)/))) out.split = parseInt(m[1]);
      else if ((m = c.match(/me (\d+) (shoqe|shoke|shok)/))) out.split = parseInt(m[1]) + 1;
      else if (/gjysm|e ndam(e)? me (shoqen|motren|vellain|te dashurin|bf)/.test(c)) out.split = 2;
      if (out.price === null && !k) { const v = moneyAt(c); if (v !== null) out.price = v; }
    }
    if (out.original_price && out.price !== null && out.original_price < out.price)
      [out.original_price, out.price] = [out.price, out.original_price];
    return out;
  }

  const api = { applicableRules, realCost, girlCost, extract, predict, tokens, isAlbanian, detectSQ, extractSQ };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.GirlMath = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
