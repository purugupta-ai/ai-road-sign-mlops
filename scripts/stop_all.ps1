# Stops the whole stack and the pipeline worker. Your data and settings are kept.
#
#   .\scripts\stop_all.ps1         stop the containers (start them again with start_all.ps1)
#   .\scripts\stop_all.ps1 -Down   also remove the containers (the data in the Docker volumes is still kept)
param([switch]$Down)

Set-Location (Split-Path -Parent $PSScriptRoot)
$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

& $python -m src.orchestration.worker stop
$groups = @("--profile", "monitoring", "--profile", "mlops")
if ($Down) { docker compose @groups down } else { docker compose @groups stop }
docker compose @groups ps
Write-Host "Stopped. To give the memory back to Windows, quit Docker Desktop too (right-click its tray icon, Quit)." -ForegroundColor Green
