$ErrorActionPreference = "Stop"

Write-Host "Checking local app..." -ForegroundColor Cyan
try {
    $status = Invoke-RestMethod "http://127.0.0.1:8002/api/status" -TimeoutSec 10
    $docCount = if ($null -ne $status.knowledge_files) { $status.knowledge_files } else { $status.documents }
    Write-Host ("Local app is running with {0} knowledge files." -f $docCount) -ForegroundColor Green
} catch {
    throw "Local app is not reachable on http://127.0.0.1:8002. Start it first with .\start-local-app.ps1"
}

try {
    $cloudflared = (Get-Command cloudflared -ErrorAction Stop).Source
} catch {
    $fallback = "C:\Program Files (x86)\cloudflared\cloudflared.exe"
    if (Test-Path $fallback) {
        $cloudflared = $fallback
    } else {
        throw "cloudflared is not installed. Install it with: .\install-cloudflared.ps1"
    }
}

Write-Host "Opening public tunnel for http://127.0.0.1:8002 ..." -ForegroundColor Cyan
Write-Host "Keep this window open. Cloudflare will print the public URL." -ForegroundColor Yellow
& $cloudflared tunnel --url http://127.0.0.1:8002
