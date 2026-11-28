# Run Codex CLI as an automated anti-leakage and code quality reviewer
param(
    [string]$Prompt = "Audit src/features.py, src/residuals.py, src/validation.py, and src/models_nn.py for any future data leakage, test-set fitting, asset_id memorization, or bugs. Reply concisely with file:line findings."
)
$ErrorActionPreference = "Stop"
cmd /c codex exec "$Prompt"
