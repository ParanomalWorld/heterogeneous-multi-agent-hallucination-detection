<# Runs every experiment of the paper on the REAL models, then builds all figures.
   .\run_paper_experiments.ps1            (8 GB laptop: 3B model, no Tier-2)  ~1.5-3 hours on CPU
   .\run_paper_experiments.ps1 -Tier2 -Model llama-3.1-8b      (16 GB laptop)
   Close other apps. Do not press Ctrl+C. Results -> results\ , figures -> paper_figures\ #>
param([string]$Model = "llama-3.2-3b", [switch]$Tier2)
$ErrorActionPreference = "Stop"
if (Test-Path ".\.venv\Scripts\python.exe") { . .\.venv\Scripts\Activate.ps1 }
$t2 = @(); if (-not $Tier2) { $t2 = @("--no-tier2") }
function Run($title, [string[]]$cmd) {
    Write-Host "`n=== $title ===" -ForegroundColor Cyan
    & python @cmd; if ($LASTEXITCODE -ne 0) { throw "FAILED: $title" }
}
Run "1/7 NLI precision ablation"            @("nli_selftest.py")
Run "2/7 Benchmark + ablation + budget sweep" (@("hallu_bench.py", "--n", "150") + $t2)
Run "3/7 Stability over 5 random splits"     (@("hallu_bench.py", "--n", "80", "--seeds-only", "--seeds", "13,21,42,7,99") + $t2)
Run "4/7 Query-wording robustness"          @("eval_paraphrase.py")
Run "5/7 End-to-end with the real LLM"      (@("evaluate_e2e.py", "--model", $Model) + $t2)
Run "6/7 Threshold calibration (dev/test)"  @("calibrate_thresholds.py", "--n", "150")
Run "7/7 Paper figures + tables"            @("make_paper_figures.py")
Write-Host "`nDONE. Open paper_figures\ (PNG for Word, PDF for LaTeX), tables.md and captions.md" -ForegroundColor Green
