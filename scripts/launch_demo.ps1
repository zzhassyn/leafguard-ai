# Launch LeafGuard Local Industrial Dashboard (100% local, no Node.js needed)
$ErrorActionPreference = "Stop"
Write-Host "Starting LeafGuard Predictive Maintenance Dashboard at http://127.0.0.1:8000 ..." -ForegroundColor Green
& .\.venv\Scripts\uvicorn.exe app.backend:app --host 127.0.0.1 --port 8000 --reload
