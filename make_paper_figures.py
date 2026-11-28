"""Publication figures + tables for the paper, generated ONLY from this project's own result files.

Inputs (whatever exists is used; missing ones are skipped with a message):
  results/bench_summary.json, results/bench_predictions.jsonl   <- python hallu_bench.py --n 150 [--no-tier2]
  results/bench_seeds.json                                        <- python hallu_bench.py --n 150 --seeds 13,21,42,7,99
  results/e2e_summary.json, results/e2e_runs.jsonl               <- python evaluate_e2e.py
  results/paraphrase_summary.json                                 <- python eval_paraphrase.py
  results/nli_ablation.json                                       <- python nli_selftest.py
Output: paper_figures/fig*.png (300 dpi) + .pdf (vector, for LaTeX/Word), paper_figures/tables.md, captions.md

Usage:  python make_paper_figures.py
Any figure built from MOCK runs is stamped "MOCK DATA - NOT FOR PUBLICATION".
"""
import json, statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).parent
RES = ROOT / "results"
OUT = ROOT / "paper_figures"
OUT.mkdir(exist_ok=True)

# Colour-blind-safe categorical order (validated palette), fixed per entity, never by rank
C = {"adaptive": "#257de0", "always_full": "#f47230", "heuristic_only": "#00b894", "no_verify": "#8a8a8a"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
POLICY_NAME = {"adaptive": "Adaptive (proposed)", "always_full": "Always-full NLI",
               "heuristic_only": "Heuristic-only", "no_verify": "No verification"}
INK, MUTED, GRID = "#1f1f1f", "#5d5d5d", "#e7e7e7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "pdf.fonttype": 42})
CAPTIONS, TABLES, MADE = [], [], []


def load(name):
    p = RES / name
    if not p.exists():
        return None
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return json.load(open(p, encoding="utf-8"))


def save(fig, name, caption, mock=False):
    if mock:
        fig.text(0.5, 0.5, "MOCK DATA - NOT FOR PUBLICATION", ha="center", va="center", rotation=20,
                 fontsize=20, color="#ec4647", alpha=0.25, weight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    MADE.append(name); CAPTIONS.append(f"**{name}** - {caption}")
    print("saved", name)


def bar_labels(ax, bars, fmt="{:.2f}", size=7):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=size, color=INK)


# ---------------------------------------------------------------- Fig 1 architecture (no data)
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 52)
    def box(x, y, w, h, title, sub, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=col + "22", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=8.5, weight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=6.6, color=MUTED)
    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#7a7a7a", lw=1))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, label, ha="center", fontsize=6, color=MUTED)
    box(0.5, 20, 13, 12, "Query", "Marathi /\nEnglish", "#8a8a8a")
    box(18, 38, 64, 11, "Orchestrator Agent (LangGraph)",
        "routing: retrieval score, LLM confidence, claim risk, time left", SERIES[6])
    box(18, 20, 14, 12, "Retriever", "e5-small + FAISS\nGR corpus", SERIES[0])
    box(35, 20, 14, 12, "Generator", "quantised Llama\n(GGUF, CPU)", SERIES[1])
    box(52, 20, 14, 12, "Verifier", "T0 heuristic\nT1/T2 NLI", SERIES[2])
    box(69, 20, 13, 12, "Critic", "error type\nverdict, risk", SERIES[4])
    box(86, 20, 13.5, 12, "Response", "flagged answer\n+ trace", "#8a8a8a")
    box(18, 2, 64, 10, "Latency Budget Monitor", "time left; on expiry -> 'Unverified' (graceful degradation)", SERIES[7])
    arrow(14, 26, 18, 26); arrow(32.5, 26, 35, 26); arrow(49.5, 26, 52, 26)
    arrow(66.5, 26, 69, 26); arrow(82.5, 26, 86, 26)
    for x in (25, 42, 59, 75.5):
        ax.annotate("", (x, 32), (x, 38), arrowprops=dict(arrowstyle="<|-|>", color="#b0b0b0", lw=0.8))
        ax.annotate("", (x, 20), (x, 12), arrowprops=dict(arrowstyle="<|-|>", color="#b0b0b0", lw=0.8, ls=":"))
    save(fig, "fig1_architecture", "Architecture of the proposed resource-constrained heterogeneous multi-agent "
         "framework. The Orchestrator routes each query through Retriever, Generator, a cost-ordered Verifier "
         "cascade and the Critic under a per-query latency budget; all models run locally on CPU.")


# ---------------------------------------------------------------- benchmark figures
def fig_bench(bench, preds):
    mock = bench.get("mock_nli", False)
    pols = [p for p in bench["policies"]]
    names = [p["policy"] for p in pols]
    # Fig 2: P/R/F1 by policy
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    metrics = ["precision", "recall", "f1", "accuracy"]; w = 0.8 / len(pols)
    for i, p in enumerate(pols):
        xs = [j + (i - (len(pols) - 1) / 2) * w for j in range(len(metrics))]
        b = ax.bar(xs, [p[m] for m in metrics], w * 0.92, color=C.get(p["policy"], SERIES[i]),
                   label=POLICY_NAME.get(p["policy"], p["policy"]))
        bar_labels(ax, b)
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels(["Precision", "Recall", "F1-score", "Accuracy"])
    ax.set_ylim(0, 1.12); ax.set_ylabel("Score"); ax.legend(ncol=len(pols), loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=7.5)
    save(fig, "fig2_detection_metrics", f"Hallucination-detection performance of verification policies on "
         f"MH-PolicyHalluBench (n = {bench['n_items']} answers). Y-axis starts at zero.", mock)
    # Fig 3: quality vs cost - two panels (no dual axis)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    lab = [POLICY_NAME.get(n, n).replace(" (proposed)", "\n(proposed)") for n in names]
    b = a1.bar(lab, [p["f1"] for p in pols], 0.55, color=[C.get(n) for n in names]); bar_labels(a1, b)
    a1.set_ylim(0, 1.1); a1.set_title("(a) Detection F1"); a1.tick_params(axis="x", labelsize=7)
    b = a2.bar(lab, [p["mean_ms"] for p in pols], 0.55, color=[C.get(n) for n in names]); bar_labels(a2, b, "{:.0f}")
    a2.set_title("(b) Mean verification time per answer (ms)"); a2.tick_params(axis="x", labelsize=7)
    a2.set_ylim(0, max(p["mean_ms"] for p in pols) * 1.2 or 1)
    fig.tight_layout()
    save(fig, "fig3_quality_vs_cost", "(a) Detection F1 and (b) mean verification latency per answer for each "
         "policy on CPU. NLI calls per answer: " + ", ".join(f"{POLICY_NAME.get(p['policy'])} {p['nli_calls_per_item']}"
                                                            for p in pols) + ".", mock)
    # Fig 4: recall by type
    types = list(pols[0]["recall_by_type"])
    fig, ax = plt.subplots(figsize=(6.2, 2.8)); w = 0.8 / len(pols)
    for i, p in enumerate(pols):
        xs = [j + (i - (len(pols) - 1) / 2) * w for j in range(len(types))]
        b = ax.bar(xs, [p["recall_by_type"][t] for t in types], w * 0.92, color=C.get(p["policy"]),
                   label=POLICY_NAME.get(p["policy"])); bar_labels(ax, b)
    nice = {"NUM_SWAP": "Numeric swap", "NEGATION": "Negation", "CROSS_DOC": "Cross-document", "FABRICATED": "Fabricated rule"}
    ax.set_xticks(range(len(types))); ax.set_xticklabels([f"{nice.get(t, t)}\n(n={bench['counts'].get(t, '?')})" for t in types])
    ax.set_ylim(0, 1.15); ax.set_ylabel("Recall"); ax.legend(ncol=len(pols), loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=7.5)
    save(fig, "fig4_recall_by_type", "Recall per hallucination type. Numeric swaps are caught by the Tier-0 numeric "
         "guard; negations and unsupported content require NLI verification.", mock)
    # Fig 5: confusion matrix (adaptive) + Fig 6: ROC
    if preds:
        rows = [r for r in preds if r["policy"] == "adaptive"] or preds
        tp = sum(r["pred"] and r["label"] for r in rows); fp = sum(r["pred"] and not r["label"] for r in rows)
        fn = sum(not r["pred"] and r["label"] for r in rows); tn = sum(not r["pred"] and not r["label"] for r in rows)
        fig, ax = plt.subplots(figsize=(3.2, 2.9)); ax.grid(False)
        m = [[tn, fp], [fn, tp]]; mx = max(max(r) for r in m) or 1
        ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#1757ac"]), vmin=0, vmax=mx)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(m[i][j]), ha="center", va="center", fontsize=12, weight="bold",
                        color="white" if m[i][j] > mx * 0.55 else INK)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Faithful", "Hallucinated"]); ax.set_yticks([0, 1])
        ax.set_yticklabels(["Faithful", "Hallucinated"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for s in ax.spines.values(): s.set_visible(False)
        save(fig, "fig5_confusion_matrix", f"Confusion matrix of the adaptive policy (TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}).", mock)
        if all("score" in r for r in preds):
            fig, ax = plt.subplots(figsize=(3.6, 3.2))
            aucs = {}
            for k, pol in enumerate(dict.fromkeys(r["policy"] for r in preds)):
                rr = [r for r in preds if r["policy"] == pol]
                fpr, tpr, auc = roc(rr); aucs[pol] = auc
                ax.plot(fpr, tpr, lw=2, color=C.get(pol, SERIES[k]), label=f"{POLICY_NAME.get(pol, pol)} (AUC {auc:.3f})")
            ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#b0b0b0")
            ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
            ax.legend(loc="lower right", fontsize=7)
            save(fig, "fig6_roc", "ROC curves of the answer-level hallucination score (max over claims of 1 - P(entailment); "
                 "Tier-0 numeric mismatch = 1).", mock)
            TABLES.append("| Policy | ROC-AUC |\n|---|---|\n" + "\n".join(f"| {POLICY_NAME.get(k, k)} | {v:.3f} |" for k, v in aucs.items()))
    # Fig 8: budget sweep
    sw = bench.get("budget_sweep") or []
    if sw:
        fig, ax = plt.subplots(figsize=(4.6, 2.8))
        xs = [s["budget_s"] for s in sw]
        ax.plot(xs, [s["f1"] for s in sw], marker="o", ms=5, lw=2, color=SERIES[0], label="Detection F1")
        ax.plot(xs, [s["claim_coverage"] for s in sw], marker="s", ms=5, lw=2, color=SERIES[1], label="Claims verified (share)")
        ax.plot(xs, [s["degraded_share"] for s in sw], marker="^", ms=5, lw=2, color=SERIES[2], label="Answers flagged 'Unverified'")
        ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([f"{x:g}" for x in xs])
        ax.set_xlabel("Verification latency budget (s, log scale)"); ax.set_ylabel("Rate"); ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7, loc="lower right")
        save(fig, "fig8_budget_sweep", "Graceful degradation: effect of the verification latency budget on detection F1, "
             "claim coverage and the share of answers returned as 'Unverified' (adaptive policy).", mock)
    TABLES.append(policy_table(bench))


def roc(rows):
    pts = sorted(rows, key=lambda r: -r["score"]); P = sum(r["label"] for r in rows) or 1; N = (len(rows) - P) or 1
    fpr, tpr, tp, fp, last = [0.0], [0.0], 0, 0, None
    for r in pts:
        if last is not None and r["score"] != last:
            fpr.append(fp / N); tpr.append(tp / P)
        tp += r["label"]; fp += 1 - r["label"]; last = r["score"]
    fpr.append(fp / N); tpr.append(tp / P)
    auc = sum((fpr[i] - fpr[i - 1]) * (tpr[i] + tpr[i - 1]) / 2 for i in range(1, len(fpr)))
    return fpr, tpr, auc


def policy_table(b):
    L = [f"Table: detection results on MH-PolicyHalluBench (n = {b['n_items']}; {b['counts']})", "",
         "| Policy | Precision | Recall | F1 | Accuracy | False-alarm | Type acc. | NLI calls/answer | Mean ms | P95 ms |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for p in b["policies"]:
        L.append(f"| {POLICY_NAME.get(p['policy'], p['policy'])} | {p['precision']:.3f} | {p['recall']:.3f} | {p['f1']:.3f} | "
                 f"{p['accuracy']:.3f} | {p['false_alarm_rate']:.3f} | {p['type_accuracy_on_detected']:.3f} | "
                 f"{p['nli_calls_per_item']} | {p['mean_ms']} | {p['p95_ms']} |")
    return "\n".join(L)


# ---------------------------------------------------------------- Fig 7 seed robustness (k-fold analogue)
def fig_seeds(sd):
    rows = sd["per_seed"]; pols = list(dict.fromkeys(r["policy"] for r in rows))
    fig, ax = plt.subplots(figsize=(4.8, 2.8)); L = ["| Policy | F1 mean | F1 std | per seed |", "|---|---|---|---|"]
    for i, pol in enumerate(pols):
        v = [r["f1"] for r in rows if r["policy"] == pol]; seeds = [r["seed"] for r in rows if r["policy"] == pol]
        mu, sdv = st.mean(v), (st.stdev(v) if len(v) > 1 else 0)
        ax.bar(i, mu, 0.55, color=C.get(pol, SERIES[i]), alpha=0.9)
        ax.errorbar(i, mu, yerr=sdv, color=INK, capsize=4, lw=1)
        ax.scatter([i + (k - (len(v) - 1) / 2) * 0.06 for k in range(len(v))], v, s=14, color="white", edgecolor=INK, lw=0.8, zorder=3)
        ax.annotate(f"{mu:.3f} ± {sdv:.3f}", (i, mu + sdv), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7)
        L.append(f"| {POLICY_NAME.get(pol, pol)} | {mu:.3f} | {sdv:.3f} | " + ", ".join(f"{s}:{x:.3f}" for s, x in zip(seeds, v)) + " |")
    ax.set_xticks(range(len(pols))); ax.set_xticklabels([POLICY_NAME.get(p, p) for p in pols], fontsize=7.5)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Detection F1")
    save(fig, "fig7_seed_stability", f"Stability across {len(set(r['seed'] for r in rows))} independently sampled benchmark "
         "splits (bars: mean, whiskers: ±1 SD, dots: individual splits).", sd.get("mock_nli", False))
    TABLES.append("Table: F1 stability across random benchmark splits\n\n" + "\n".join(L))


# ---------------------------------------------------------------- Fig 9 latency breakdown
def fig_latency(e2e):
    lat = e2e["latency_ms_mean"]; stages = ["retrieval", "generation", "precheck", "verification", "critic"]
    mock = e2e.get("model") == "mock"
    fig, ax = plt.subplots(figsize=(6.2, 1.6)); left = 0; tot = sum(lat.get(s, 0) for s in stages) or 1
    for i, s in enumerate(stages):
        v = lat.get(s, 0)
        ax.barh(0, v, left=left, color=SERIES[i], edgecolor="white", lw=1.5, label=f"{s.capitalize()} ({v / 1000:.2f} s)" if v >= 100 else f"{s.capitalize()} ({v:.0f} ms)")
        if v / tot > 0.08:
            ax.text(left + v / 2, 0, f"{v / tot:.0%}", ha="center", va="center", color="white", fontsize=7.5, weight="bold")
        left += v
    ax.set_yticks([]); ax.set_xlabel("Mean time per query (ms)"); ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    save(fig, "fig9_latency_breakdown", f"Mean end-to-end latency per query by agent on CPU ({e2e['model']}, "
         f"{e2e['n_queries']} queries). Verification adds a small share compared with generation.", mock)
    TABLES.append("Table: mean latency per stage (ms)\n\n| " + " | ".join(lat) + " |\n|" + "---|" * len(lat) +
                  "\n| " + " | ".join(str(v) for v in lat.values()) + " |")


# ---------------------------------------------------------------- Fig 10 retrieval robustness
def fig_paraphrase(pp):
    sm = {k: v for k, v in pp["summary"].items() if k != "out_of_scope"}
    names = list(sm); mets = [("hit@1", "Hit@1"), ("hit@3", "Hit@3"), ("MRR", "MRR")]
    fig, ax = plt.subplots(figsize=(6.4, 2.8)); w = 0.8 / len(mets)
    for i, (k, lab) in enumerate(mets):
        xs = [j + (i - 1) * w for j in range(len(names))]
        b = ax.bar(xs, [sm[n][k] for n in names], w * 0.92, color=SERIES[i], label=lab); bar_labels(ax, b, "{:.2f}", 5.5)
    nice = {"original": "Original", "mr_paraphrase": "Marathi\nparaphrase", "en_paraphrase": "English\nparaphrase",
            "romanized": "Romanised\nMarathi", "keywords": "Keywords", "spelling_variant": "Spelling\nvariant"}
    ax.set_xticks(range(len(names))); ax.set_xticklabels([f"{nice.get(n, n)}\n(n={sm[n]['n']})" for n in names], fontsize=7)
    ax.set_ylim(0, 1.15); ax.set_ylabel("Score"); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=7.5)
    bi = ROOT / "index" / "build_info.json"
    dummy = bi.exists() and json.load(open(bi)).get("model") == "dummy"
    save(fig, "fig10_query_robustness", "Retrieval robustness to query formulation (expected Government Resolution "
         "among top-k evidence).", dummy)


# ---------------------------------------------------------------- Fig 11 NLI precision ablation
def fig_nli(ab):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.6, 2.4))
    labs = [r["precision"] for r in ab]
    b = a1.bar(labs, [r["correct"] / r["n"] for r in ab], 0.5, color=SERIES[:len(ab)]); bar_labels(a1, b)
    a1.set_ylim(0, 1.1); a1.set_title("(a) Accuracy on probe pairs")
    b = a2.bar(labs, [r["ms_per_pair"] for r in ab], 0.5, color=SERIES[:len(ab)]); bar_labels(a2, b, "{:.0f}")
    a2.set_title("(b) Inference time (ms / pair)"); a2.set_ylim(0, max(r["ms_per_pair"] for r in ab) * 1.25)
    fig.tight_layout()
    save(fig, "fig11_nli_quantisation", f"Ablation of NLI weight precision on CPU ({ab[0]['n']} bilingual probe pairs). "
         "int8 halves latency but loses contradiction sensitivity; float32 is used by default.")


def main():
    fig_architecture()
    bench, preds = load("bench_summary.json"), load("bench_predictions.jsonl")
    if bench: fig_bench(bench, preds)
    else: print("skip benchmark figures: run  python hallu_bench.py --n 150 --no-tier2")
    sd = load("bench_seeds.json")
    if sd: fig_seeds(sd)
    else: print("skip seed stability: run  python hallu_bench.py --n 80 --no-tier2 --seeds-only --seeds 13,21,42,7,99")
    e2e = load("e2e_summary.json")
    if e2e: fig_latency(e2e)
    else: print("skip latency breakdown: run  python evaluate_e2e.py --no-tier2")
    pp = load("paraphrase_summary.json")
    if pp: fig_paraphrase(pp)
    else: print("skip query robustness: run  python eval_paraphrase.py")
    ab = load("nli_ablation.json")
    if ab: fig_nli(ab)
    else: print("skip NLI ablation: run  python nli_selftest.py")
    (OUT / "tables.md").write_text("\n\n".join(TABLES) + "\n", encoding="utf-8")
    (OUT / "captions.md").write_text("\n\n".join(CAPTIONS) + "\n", encoding="utf-8")
    print(f"\n{len(MADE)} figures -> {OUT}  (PNG 300 dpi + PDF). Captions: captions.md, numbers: tables.md")


if __name__ == "__main__":
    main()
