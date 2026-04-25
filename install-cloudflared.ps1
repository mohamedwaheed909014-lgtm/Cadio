$ErrorActionPreference = "Stop"

Write-Host "Installing Cloudflare Tunnel..." -ForegroundColor Cyan
winget install --id Cloudflare.cloudflared -e

Write-Host "Done. Verify with:" -ForegroundColor Green
Write-Host "  cloudflared --version"
Write-Host "If the current terminal still does not recognize it, use:" -ForegroundColor Yellow
Write-Host "  & 'C:\Program Files (x86)\cloudflared\cloudflared.exe' --version"
