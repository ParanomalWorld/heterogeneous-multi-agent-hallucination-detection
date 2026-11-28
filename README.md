# NitiSatya — Resource-Constrained Heterogeneous Multi-Agent Framework for Hallucination Detection in Multilingual Public Policy Queries

M.Tech research project · Department of Computer Science & Engineering, G H Raisoni College of Engineering, Nagpur
Centre of Excellence — Digital Technology · Student: Himanshu D Dongare · Guide: Dr. Prasad Lokulwar · Co-Guide: Dr. Mangala Madankar

An **offline, CPU-only** question-answering system for **Maharashtra Government Resolutions (GRs)** that answers citizen
questions in **Marathi or English** and **detects hallucinated claims** in the answer before the citizen sees it.
Every claim is checked against the official policy text and labelled *Supported*, *Fabricated number*,
*Contradiction*, *Unsupported* or *Unchecked*. The answer is flagged **Verified / Partially verified / Hallucinated /
Unverified / Abstained**, and the full decision trace is shown.

---

## 1. Research summary

**Problem.** LLM assistants for government schemes produce fluent answers that can contain wrong amounts, dates or
eligibility rules. Existing verification methods run heavy checks on every answer, which is too slow for real-time use
on ordinary, non-GPU hardware. They also use homogeneous models of the same size and mostly support English only.

**Approach.** Five specialised agents coordinated by a latency-aware orchestrator:

```
Citizen question (मराठी / English)
   │
   ▼
Orchestrator Agent (LangGraph) ── Latency Budget Monitor (elapsed / budget)
   │  routes on: retrieval score · generator confidence · claim risk · time left
   ▼
Retriever Agent   multilingual-e5-small + FAISS over ~6,400 GR chunks (300 GRs)
   ▼
Generator Agent   quantised Llama (GGUF Q4_K_M, llama.cpp, CPU) · [n] citations · NOT_FOUND abstention
   │              · streamed tokens · token-probability confidence
   ▼
Verifier Agent    heterogeneous cascade (cheap → expensive, only as deep as needed)
   │                Tier-0  numeric grounding + lexical support          ~1 ms / claim
   │                Tier-1  multilingual mDeBERTa-v3 NLI                ~0.1 s / claim
   │                Tier-2  deep multi-window NLI / DeBERTa-v3-large    only for uncertain claims
   ▼
Critic Agent      error type per claim · verdict · risk · reasons (rule-based, auditable)
   ▼
Answer + coloured claims + evidence + decision trace   (budget exceeded → "Unverified", never blocked)
```

**Contributions**
1. **Cost-aware heterogeneous verification cascade.** Routing uses risk, confidence and the remaining latency budget.
   It is compared with *always-full* (homogeneous), *heuristic-only* and *no-verification* baselines.
2. **Numeric-grounding guard for Indian policy text.** It understands Devanagari digits (१०,०००) and Indian number
   format (1,00,000). Amounts and dates that appear in no evidence are flagged as numeric fabrication.
3. **MH-PolicyHalluBench.** A Marathi policy hallucination benchmark built from the GR corpus with controlled
   perturbations (number swap, negation, cross-document, fabricated rule). It is complemented by human-labelled
   claims from real LLM answers.
4. **Graceful degradation analysis.** Detection F1 and claim coverage as a function of the latency budget, fully
   offline on CPU.

**Design decisions (documented findings)**
- *DeBERTa-v3-large-MNLI* is English-only and the GR evidence is Marathi. The main verifier is therefore the
  multilingual mDeBERTa-v3 (XNLI). The large model is used for English–English pairs (Tier-2).
- *int8 quantisation* of the NLI model was faster (25 vs 59 ms per pair) but lost accuracy on contradictions
  (6/9 vs 8/9 in `nli_selftest.py`). It is therefore off by default and reported as an ablation.
- The system **detects** hallucinations only. It never rewrites the answer.

**Project timeline**

| Month | Milestone |
|---|---|
| Oct 2026 | Corpus, cleaning, chunking, FAISS index, Retriever Agent |
| Nov 2026 | Quantised Llama Generator Agent + evidence-grounded generation |
| Dec 2026 | Verifier Agent (NLI cascade), benchmark |
| Jan 2027 | Critic + Orchestrator (latency budget, graceful degradation) |
| Feb 2027 | Multilingual integration, web application, end-to-end evaluation |
| Mar–May 2027 | Human evaluation, research paper, final report and demo |

---

## 2. Requirements

| | Minimum (8 GB laptop) | Recommended (16 GB laptop) |
|---|---|---|
| OS | Windows 10/11 64-bit | Windows 10/11 64-bit |
| Python | 3.10 – 3.12, 64-bit, "Add to PATH" ticked | same |
| RAM | 8 GB → `llama-3.2-3b`, Tier-1 NLI | 16 GB → `llama-3.1-8b`, Tier-1 + Tier-2 NLI |
| Free disk | ~12 GB | ~18 GB |
| Internet | only for the first setup | only for the first setup |
| GPU | not needed | not needed |

---

## 3. Setup (copy-paste commands)

Open **PowerShell** (or the VS Code terminal) and run:

```powershell
# 1. Get the code
git clone https://github.com/ParanomalWorld/heterogeneous-multi-agent-hallucination-detection.git
cd heterogeneous-multi-agent-hallucination-detection

# 2. One-shot setup (30-60 min, mostly downloads)
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1                                  # 8 GB laptop
# .\setup.ps1 -Model llama-3.1-8b -Tier2     # 16 GB laptop (use this instead)

# 3. Start the web application
.\run_app.ps1                                # 8 GB laptop
# .\run_app.ps1 -Model llama-3.1-8b -Tier2   # 16 GB laptop
```

The browser opens **http://127.0.0.1:8000**. Wait until the status pill turns green (first model load takes about
1 minute), then ask a question. `setup.ps1` is safe to re-run; it skips steps that are already done.

<details>
<summary><b>Manual setup (what setup.ps1 does, step by step)</b></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install llama-cpp-python --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python build_index.py            # only if index\ is missing (5-20 min)
python download_model.py         # or: python download_model.py llama-3.1-8b
python download_nli.py           # or: python download_nli.py --tier2
python tests/smoke_test.py       # expect: ALL PASS
python nli_selftest.py           # float32 should score ~8/9
```
</details>

**Shortcut for a slow connection:** copy the `models\` folder (and `index\` if present) from a working laptop with a pen drive
before running `setup.ps1`. The download steps then finish instantly.

---

## 4. Everyday use

Each new terminal: `.\.venv\Scripts\Activate.ps1` (not needed for `run_app.ps1`, which does it itself).

| Task | Command |
|---|---|
| Web app | `.\run_app.ps1` |
| Web app without any model (UI demo) | `.\run_app.ps1 -Mock` |
| Full 5-agent pipeline in the terminal | `python orchestrator.py "अंगणवाडी सेविकांना मानधन किती मिळते?" --no-tier2` |
| Interactive terminal chat | `python orchestrator.py --chat --no-tier2` |
| Try a baseline policy | `python orchestrator.py "<question>" --policy always_full` (or `heuristic_only`, `no_verify`) |
| Tight latency budget (shows graceful degradation) | `python orchestrator.py "<question>" --budget 5` |
| Retriever only | `python retriever_agent.py "Birsa Munda Krishi Kranti Yojana subsidy" -k 3 --lang mr` |
| Verifier demo | `python verifier_agent.py` |
| Prove it is offline | turn Wi-Fi off, then run `.\run_app.ps1` |

In the web app, **Demo: inject hallucination** deliberately changes a number or negates a sentence in the
generated answer. This shows live that the verifier catches it. It is a labelled test mode only.

---

## 5. Evaluation (produces the paper's tables and figures)

| Step | Command | Output in `results\` | Time (CPU) |
|---|---|---|---|
| NLI sanity check (float32 vs int8) | `python nli_selftest.py` | console | 1 min |
| Main benchmark + policy ablation + budget sweep | `python hallu_bench.py --n 150 --no-tier2` | `bench_tables.md`, `fig_policy_tradeoff.png`, `fig_budget_sweep.png` | 20-40 min |
| Robustness to query wording (Marathi / English / romanised / keywords) | `python eval_paraphrase.py` | `paraphrase_table.md` | 1 min |
| End-to-end with the real LLM | `python evaluate_e2e.py --no-tier2` | `e2e_summary.json`, `e2e_annotation.csv` | 15-30 min |
| Human agreement (after filling `human_label` in the CSV) | `python evaluate_e2e.py --score results\e2e_annotation.csv` | `e2e_human_scores.json` | instant |
| Retrieval metrics (Nov milestone) | `python evaluate_nov.py --no-gen` | `logs\eval_summary.json` | 1 min |

The web app's **Evaluation** tab shows these results. **History** lists every query, with a downloadable JSON audit
report.

---

## 6. Repository structure

```
├── data/chunks.jsonl         GR corpus: cleaned, chunked (Marathi + English)
├── index/                    FAISS index + metadata (built by build_index.py)
├── models/                   downloaded GGUF LLM + NLI models (not in git)
├── web/index.html            web UI (no CDN, works offline)
├── common.py                 text cleaning, embedder
├── build_index.py            Oct: build FAISS index
├── retriever_agent.py        Oct: Retriever Agent
├── nov_config.py             Nov: LLM settings / model registry
├── download_model.py         Nov: download quantised Llama (resumes on network drops)
├── generator_agent.py        Nov: Generator Agent (streaming + confidence)
├── pipeline.py, evaluate_nov.py   Nov: retriever→generator pipeline + metrics
├── hallu_config.py           Phase 2: all thresholds (reported in the paper)
├── text_utils.py             claim splitting, Devanagari/Indian numbers (Tier-0)
├── verifier_agent.py         Verifier Agent (Tier-0/1/2)
├── critic_agent.py           Critic Agent (taxonomy, verdict, risk)
├── orchestrator.py           Orchestrator Agent + Latency Budget Monitor (LangGraph)
├── app.py                    local web server (FastAPI, streaming)
├── download_nli.py           download NLI models
├── hallu_bench.py            MH-PolicyHalluBench + ablation
├── evaluate_e2e.py           end-to-end + human annotation
├── eval_paraphrase.py/.json  query-variation robustness
├── nli_selftest.py           NLI sanity check
├── tests/smoke_test.py       10-second self test (mock models)
├── setup.ps1, run_app.ps1    one-shot setup / start web app
└── SETUP.md, SETUP_PHASE2.md, PROMPTS.md   detailed notes
```

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `running scripts is disabled` | `Set-ExecutionPolicy -Scope Process Bypass`, then re-run |
| `index\build_info.json not found` | `python build_index.py` |
| `...gguf not found` | `python download_model.py` (or `llama-3.1-8b`) |
| `OfflineModeIsEnabled` while downloading | open a **new** terminal, or `Remove-Item Env:HF_HUB_OFFLINE` |
| Download stops (`timed out`, `getaddrinfo failed`) | Wi-Fi dropped: run the same command again (it resumes), or download the `.gguf` link it prints in Chrome and put it in `models\` |
| `No module named ...` | activate the venv: `.\.venv\Scripts\Activate.ps1`, then `pip install -r requirements.txt` |
| VS Code asks to create a virtual environment | choose **No** if you already ran `setup.ps1` (it created `.venv`) |
| Message "Could not reach the Hub ... Using cached ..." | not an error: offline mode is on and the local model copy is used |
| Web page says "Models not ready" | wait for the green status pill (~1 min) |
| Very slow | close other apps; use the 3B model and `--no-tier2`; reduce `MAX_NEW_TOKENS` in `nov_config.py` |
| Port 8000 busy | `.\run_app.ps1 -Port 8010` |
| `OSError: [WinError -1073741795] Windows Error 0xc000001d` when the LLM loads | this CPU cannot run the prebuilt llama-cpp DLL (missing AVX2/AVX-512). Use the Ollama backend, see **7.1** below |

### 7.1 CPU error `0xc000001d` → use Ollama (no compiler needed)
The generator falls back to a local [Ollama](https://ollama.com/download) server automatically. Ollama picks the
right build for the CPU at runtime. It is still the same quantised Llama, offline after one download.

```powershell
# 1. Install Ollama for Windows from https://ollama.com/download (it starts in the background)
# 2. Download the model once (~2 GB; 16 GB laptop: ollama pull llama3.1:8b)
ollama pull llama3.2:3b
# 3. Run as usual - the log shows "[generator] using Ollama model ..."
.\run_app.ps1                                # or: .\run_app.ps1 -Model llama-3.1-8b -Tier2
```
Optional: `$env:HALLU_LLM_BACKEND = "ollama"` forces Ollama. With Ollama the token-confidence score is not
available (shown as "–"). Everything else works the same.


---

## 8. Models and data

| Role | Model | Size |
|---|---|---|
| Retriever embeddings | `intfloat/multilingual-e5-small` | ~470 MB |
| Generator (8 GB) | `bartowski/Llama-3.2-3B-Instruct-GGUF` (Q4_K_M) | ~2.0 GB |
| Generator (16 GB) | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` (Q4_K_M) | ~4.9 GB |
| Verifier Tier-1 | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | ~560 MB |
| Verifier Tier-2 | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | ~0.9–1.7 GB |

The corpus consists of publicly available Maharashtra Government Resolutions (English + Marathi). All models are open-source
and run locally; no data leaves the machine.

---

## 9. References (selected)

Raza et al., *TRiSM for Agentic AI*, AI Open 2026 · Elchafei & Abu-Elkheir, *Hallucination Detectives*, SemEval-2025 ·
Lelong et al., *Agentic RAG with Knowledge Graphs*, ECAI 2025 · LangChain, *LangGraph*, 2024 · Saad-Falcon et al., *ARES*, 2024 ·
Hong et al., *MetaGPT*, 2023 · Dhuliawala et al., *Chain-of-Verification*, ACL Findings 2024 · Wu et al., *AutoGen*, 2023 ·
Yao et al., *ReAct*, 2023. Full list in the synopsis.
