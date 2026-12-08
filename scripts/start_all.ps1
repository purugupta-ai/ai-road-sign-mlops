# Starts the whole stack (API, dashboard, MLflow, Prefect, Prometheus, Grafana, Alertmanager, Pushgateway),
# waits until the API and the dashboard are healthy, starts the pipeline worker (what runs the Prefect "Run" buttons and
# the schedules) in the background and opens the pages in your browser.
#
#   .\scripts\start_all.ps1                everything
#   .\scripts\start_all.ps1 -CoreOnly      only the API and the dashboard
#   .\scripts\start_all.ps1 -NoPipeline    everything except the pipeline worker
#   .\scripts\start_all.ps1 -NoBrowser     do not open the pages
#   .\scripts\start_all.ps1 -WaitForDocker wait (up to 5 minutes) for Docker Desktop to be ready instead of stopping (used at login)
param([switch]$CoreOnly, [switch]$NoBrowser, [switch]$NoPipeline, [switch]$WaitForDocker)

Set-Location (Split-Path -Parent $PSScriptRoot)
$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

$dockerDeadline = (Get-Date).AddMinutes(5)
while ($true) {
    docker info *> $null
    if ($LASTEXITCODE -eq 0) { break }
    if (-not $WaitForDocker -or (Get-Date) -gt $dockerDeadline) {
        Write-Host "Docker is not running. Open Docker Desktop, wait for the green 'Engine running', then run this again." -ForegroundColor Yellow
        exit 1
    }
    Start-Sleep -Seconds 10
}
if (-not (Test-Path "runs\serving_cache\aliases.json")) {
    Write-Host "The model bundle is missing, so the API will start without a model." -ForegroundColor Yellow
    Write-Host "Create it once with:  python -m src.serving.run --export-bundle" -ForegroundColor Yellow
}

if ($CoreOnly) { $groups = @() } else { $groups = @("--profile", "monitoring", "--profile", "mlops") }
Write-Host "Starting the containers..."
docker compose @groups up -d
if ($LASTEXITCODE -ne 0) { Write-Host "docker compose failed, see the message above." -ForegroundColor Red; exit 1 }

Write-Host "Waiting for the API and the dashboard (up to 6 minutes; the models load slowly after a restart)..."
$deadline = (Get-Date).AddMinutes(6)
$healthy = $false
while ((Get-Date) -lt $deadline) {
    $api = docker inspect -f "{{.State.Health.Status}}" road-sign-api-1 2>$null
    $dash = docker inspect -f "{{.State.Health.Status}}" road-sign-dashboard-1 2>$null
    if ($api -eq "healthy" -and $dash -eq "healthy") { $healthy = $true; break }
    Start-Sleep -Seconds 5
}
docker compose @groups ps
if (-not $healthy) {
    Write-Host "The API or the dashboard is not healthy yet. Check:  docker compose logs api dashboard" -ForegroundColor Yellow
    exit 1
}

if (-not $CoreOnly -and -not $NoPipeline) {
    Write-Host ""
    Write-Host "Starting the pipeline worker (Prefect Run buttons and schedules)..."
    & $python -m src.orchestration.worker start
}

$pages = [ordered]@{
    "Dashboard (start here)" = "http://localhost:8501"
    "API documentation"      = "http://localhost:8000/docs"
}
if (-not $CoreOnly) {
    $pages["MLflow"]       = "http://localhost:5000"
    $pages["Prefect"]      = "http://localhost:4200"
    $pages["Grafana"]      = "http://localhost:3000"
    $pages["Prometheus"]   = "http://localhost:9090"
    $pages["Alertmanager"] = "http://localhost:9094"
}
Write-Host ""
foreach ($name in $pages.Keys) { Write-Host ("{0,-24} {1}" -f $name, $pages[$name]) }
if (-not $NoBrowser) { foreach ($url in $pages.Values) { Start-Process $url } }
Write-Host ""
Write-Host "Everything is up. To check that every part really works:  python scripts\e2e_check.py" -ForegroundColor Green
