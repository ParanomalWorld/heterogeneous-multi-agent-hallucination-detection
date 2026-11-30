"""Threshold calibration experiment (reviewer-safe: tune on DEV, report on held-out TEST).

What it does
  1. Builds MH-PolicyHalluBench items (same generator as hallu_bench.py) and splits them by SOURCE CHUNK into
     dev / test (no chunk appears in both -> no leakage).
  2. Runs the verifier ONCE per claim and caches every signal (Tier-0 numbers + lexical overlap, Tier-1 NLI probs).
  3. Compares three decision rules, each with DEFAULT thresholds (as in hallu_config.py) and with thresholds
     TUNED on dev (grid search, objective = MCC):
       heuristic : flag if a number is missing from evidence OR lexical support < L
       nli       : flag if a number is missing OR P(entail) < E OR P(contra) >= C      (NLI on every claim)
       cascade   : flag if a number is missing OR (lexical < L AND (P(entail) < E OR P(contra) >= C))
                   -> NLI is only needed for low-lexical claims (the adaptive idea), so it is also cheaper
  4. Reports on TEST: precision, recall, F1, balanced accuracy, MCC (+ 95% bootstrap CI), false-alarm rate,
     NLI calls per answer, estimated verification ms per answer.

Usage
  python calibrate_thresholds.py --n 150              (real NLI model, ~20-40 min on CPU)
  python calibrate_thresholds.py --n 20 --mock-nli    (plumbing test only)
Output
  results/calibration_summary.json, results/calibration_table.md,
  paper_figures/fig12_calibration.png/.pdf, results/calibration_cache.jsonl (cached signals; re-runs are instant
  with --use-cache)
"""
import argparse, json, math, random, statistics as st, time
from pathlib import Path

from hallu_config import ENTAIL_T, CONTRA_T, LEXICAL_SUPPORT_T
from hallu_bench import build_items
from text_utils import split_claims, evidence_sentences, numbers
from verifier_agent import VerifierAgent

ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "paper_figures"
RULES = ["heuristic", "nli", "cascade"]
RULE_NAME = {"heuristic": "Heuristic-only (Tier-0)", "nli": "Exhaustive NLI", "cascade": "Adaptive cascade (proposed)"}
DEFAULT = {"E": ENTAIL_T, "C": CONTRA_T, "L": LEXICAL_SUPPORT_T}
GRID_E = [round(0.20 + 0.05 * i, 2) for i in range(15)]    # 0.20 .. 0.90
GRID_C = [round(0.30 + 0.05 * i, 2) for i in range(14)]    # 0.30 .. 0.95
GRID_L = [round(0.20 + 0.05 * i, 2) for i in range(15)]    # 0.20 .. 0.90


# ------------------------------------------------------------------ 1-2. signals (computed once)
def collect(items, mock):
    v = VerifierAgent(mock=mock, load_tier2=False); v.warmup()
    rows, nli_ms = [], []
    for k, it in enumerate(items):
        ev = it["evidence"]; sents = evidence_sentences(ev)
        nums = set().union(*(numbers(e["text"]) for e in ev))
        claims = []
        for c in split_claims(it["answer"]):
            t0 = v.tier0(c, sents, nums)
            r1 = v.tier1_check(c, t0); nli_ms.append(r1["ms"])
            claims.append({"missing": bool(t0["missing_numbers"]), "lex": t0["lexical"],
                           "pe": r1["probs"]["entailment"], "pc": r1["probs"]["contradiction"]})
        rows.append({"id": it["id"], "chunk_id": it["chunk_id"], "type": it["type"], "label": it["label"], "claims": claims})
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(items)} answers verified")
    return rows, (st.median(nli_ms) if nli_ms else 0.0)


# ------------------------------------------------------------------ 3. rules
def claim_flag(rule, c, t):
    if c["missing"]:
        return True, False                                   # Tier-0 numeric guard, no NLI needed
    if rule == "heuristic":
        return c["lex"] < t["L"], False
    nli_bad = c["pe"] < t["E"] or c["pc"] >= t["C"]
    if rule == "nli":
        return nli_bad, True
    if c["lex"] >= t["L"]:                                   # cascade: lexically well supported -> stop at Tier-0
        return False, False
    return nli_bad, True


def predict(rule, rows, t):
    preds, calls = [], 0
    for r in rows:
        flag = False
        for c in r["claims"]:
            f, used = claim_flag(rule, c, t); calls += used; flag |= f
        preds.append(flag if r["claims"] else True)
    return preds, calls / max(1, len(rows))


def metrics(y, p):
    tp = sum(a and b for a, b in zip(y, p)); tn = sum((not a) and (not b) for a, b in zip(y, p))
    fp = sum((not a) and b for a, b in zip(y, p)); fn = sum(a and (not b) for a, b in zip(y, p))
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "balanced_acc": (rec + spec) / 2, "mcc": (tp * tn - fp * fn) / den if den else 0.0,
            "false_alarm": fp / (fp + tn) if fp + tn else 0.0, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def tune(rule, dev):
    y = [bool(r["label"]) for r in dev]; best = None
    grid = ([{"L": l, "E": 0, "C": 2} for l in GRID_L] if rule == "heuristic" else
            [{"E": e, "C": c, "L": 2} for e in GRID_E for c in GRID_C] if rule == "nli" else
            [{"E": e, "C": c, "L": l} for e in GRID_E for c in GRID_C for l in GRID_L])
    for t in grid:
        p, calls = predict(rule, dev, t); m = metrics(y, p)
        key = (round(m["mcc"], 4), -calls)                   # best MCC; ties -> cheaper
        if best is None or key > best[0]:
            best = (key, t)
    return best[1]


def bootstrap_mcc(y, p, n=1000, seed=0):
    rng = random.Random(seed); idx = list(range(len(y))); vals = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        vals.append(metrics([y[i] for i in s], [p[i] for i in s])["mcc"])
    vals.sort(); return vals[int(0.025 * n)], vals[int(0.975 * n)]


# ------------------------------------------------------------------ 4. report
def figure(table, mock):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        return
    FIG.mkdir(exist_ok=True)
    col = {"heuristic": "#00b894", "nli": "#f47230", "cascade": "#257de0"}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for ax, (k, title) in zip(axes, [("mcc", "(a) MCC on test"), ("false_alarm", "(b) False-alarm rate on test"),
                                     ("calls", "(c) NLI calls per answer")]):
        for i, rule in enumerate(RULES):
            for j, ver in enumerate(("default", "tuned")):
                v = table[rule][ver][k]; x = i + (j - 0.5) * 0.36
                ax.bar(x, v, 0.34, color=col[rule], alpha=0.45 if ver == "default" else 1.0, edgecolor="white")
                ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["Heuristic", "Exhaustive\nNLI", "Adaptive\ncascade"], fontsize=7)
        ax.set_title(title, fontsize=8.5); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e7e7e7")
        ax.set_axisbelow(True)
        lo = min(0, min(table[r][v][k] for r in RULES for v in ("default", "tuned")))
        ax.set_ylim(lo * 1.15, max(1.0 if k != "calls" else 0, max(table[r][v][k] for r in RULES for v in ("default", "tuned"))) * 1.18 or 1)
    fig.text(0.5, -0.04, "light bars: default thresholds   ·   dark bars: thresholds tuned on the dev split", ha="center", fontsize=7, color="#5d5d5d")
    if mock:
        fig.text(0.5, 0.5, "MOCK DATA - NOT FOR PUBLICATION", ha="center", va="center", rotation=15, fontsize=18, color="#ec4647", alpha=0.25, weight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig12_calibration.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150); ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--mock-nli", action="store_true"); ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--dev-share", type=float, default=0.5)
    a = ap.parse_args(); RES.mkdir(exist_ok=True); cache = RES / "calibration_cache.jsonl"
    if a.use_cache and cache.exists():
        rows = [json.loads(l) for l in open(cache, encoding="utf-8")]; ms = json.load(open(RES / "calibration_ms.json"))["ms"]
        print(f"Loaded {len(rows)} cached answers")
    else:
        items = build_items(a.n, a.seed)
        print(f"Verifying {len(items)} answers once (all claims, Tier-0 + Tier-1 NLI) ...")
        t = time.time(); rows, ms = collect(items, a.mock_nli)
        print(f"done in {time.time() - t:.0f}s; median NLI time per claim {ms:.0f} ms")
        with open(cache, "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump({"ms": ms, "mock": a.mock_nli}, open(RES / "calibration_ms.json", "w"))
    mock = a.mock_nli or json.load(open(RES / "calibration_ms.json")).get("mock", False)

    chunks = sorted({r["chunk_id"] for r in rows}); random.Random(a.seed).shuffle(chunks)
    dev_chunks = set(chunks[:int(len(chunks) * a.dev_share)])
    dev = [r for r in rows if r["chunk_id"] in dev_chunks]; test = [r for r in rows if r["chunk_id"] not in dev_chunks]
    y_test = [bool(r["label"]) for r in test]
    print(f"Split by source chunk: dev {len(dev)} answers / test {len(test)} answers")

    table, out = {}, {"n_dev": len(dev), "n_test": len(test), "mock_nli": mock, "nli_ms_per_claim": ms,
                       "default_thresholds": DEFAULT, "rules": {}}
    for rule in RULES:
        tuned = tune(rule, dev); table[rule] = {}
        for ver, t in (("default", DEFAULT), ("tuned", tuned)):
            p, calls = predict(rule, test, t); m = metrics(y_test, p); lo, hi = bootstrap_mcc(y_test, p)
            table[rule][ver] = {**{k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()},
                                "mcc_ci95": [round(lo, 3), round(hi, 3)], "calls": round(calls, 2),
                                "est_ms": round(calls * ms, 1),
                                "thresholds": {k: t[k] for k in {"heuristic": "L", "nli": "EC", "cascade": "ECL"}[rule]}}
        out["rules"][rule] = table[rule]
        d, tt = table[rule]["default"], table[rule]["tuned"]
        print(f"{RULE_NAME[rule]:<30} MCC {d['mcc']:.3f} -> {tt['mcc']:.3f}   false-alarm {d['false_alarm']:.3f} -> "
              f"{tt['false_alarm']:.3f}   NLI calls/answer {tt['calls']}   tuned {tt['thresholds']}")
    json.dump(out, open(RES / "calibration_summary.json", "w"), indent=2)

    L = [f"## Table E - Threshold calibration (tuned on dev n={len(dev)}, reported on held-out test n={len(test)}, "
         f"split by source chunk)", "",
         "| Rule | Thresholds | Precision | Recall | F1 | Balanced acc. | MCC [95% CI] | False-alarm | NLI calls/answer | Est. ms/answer |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for rule in RULES:
        for ver in ("default", "tuned"):
            m = table[rule][ver]
            L.append(f"| {RULE_NAME[rule]} | {ver}: {m['thresholds']} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                     f"{m['balanced_acc']:.3f} | {m['mcc']:.3f} [{m['mcc_ci95'][0]:.3f}, {m['mcc_ci95'][1]:.3f}] | "
                     f"{m['false_alarm']:.3f} | {m['calls']} | {m['est_ms']} |")
    if mock:
        L.insert(0, "**MOCK NLI - numbers are meaningless, do not publish.**\n")
    (RES / "calibration_table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    figure(table, mock)
    print("\n" + "\n".join(L))
    print(f"\nSaved: results/calibration_table.md, results/calibration_summary.json, paper_figures/fig12_calibration.png")


if __name__ == "__main__":
    main()
