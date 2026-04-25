$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendDir = Join-Path $projectRoot "backend"
$venvPython = Join-Path $backendDir ".venv\Scripts\python.exe"

if (!(Test-Path $venvPython)) {
    throw "Virtual environment Python not found at $venvPython"
}

Write-Host "Checking Ollama..." -ForegroundColor Cyan
try {
    Invoke-RestMethod "http://127.0.0.1:11434/api/tags" -TimeoutSec 10 | Out-Null
    Write-Host "Ollama is running." -ForegroundColor Green
} catch {
    Write-Warning "Ollama does not appear to be running on http://127.0.0.1:11434"
    Write-Warning "Start Ollama first, then rerun this script."
}

Write-Host "Starting CADIO backend on http://127.0.0.1:8002 ..." -ForegroundColor Cyan
Set-Location $backendDir
& $venvPython -m uvicorn app:app --host 127.0.0.1 --port 8002
