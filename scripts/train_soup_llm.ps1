param(
    [string]$DataDir = "data",
    [string]$ArtifactsDir = "artifacts"
)
# Fine-tune local RU/KZ Engineering Explainer LLM using Soup (Layer Streaming on 4 GB VRAM)
$ErrorActionPreference = "Stop"

Write-Host "[1/4] Building 100%-grounded RU/KZ SFT dataset from ML/SHAP Fact-JSONs..." -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -m llm.build_sft_dataset --data-dir $DataDir --artifacts-dir $ArtifactsDir --out llm/data/train.jsonl

Write-Host "[2/4] Auditing numeric grounding of SFT dataset..." -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -m llm.eval_grounding --jsonl llm/data/train.jsonl

Write-Host "[3/4] Running Soup dry-run validation (Data Doctor + Hardware Fit)..." -ForegroundColor Cyan
& .\.venv\Scripts\soup.exe train --config llm/soup.yaml --dry-run

Write-Host "[4/4] Starting Soup training with Layer Streaming on RTX 3050..." -ForegroundColor Green
& .\.venv\Scripts\soup.exe train --config llm/soup.yaml --yes

Write-Host "[Export] Exporting fine-tuned model to GGUF Q4_K_M for 100% local inference..." -ForegroundColor Green
& .\.venv\Scripts\soup.exe export --model llm/output/leafguard-explainer-qwen25-3b --format gguf --quant q4_k_m
