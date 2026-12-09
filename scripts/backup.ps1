# Backs up the MLflow database, the model files and the reports to the drive set in configs\backup_config.yaml,
# and pushes the data versions with DVC. Safe to run any time (also while the stack is running).
#
#   .\scripts\backup.ps1            full backup
#   .\scripts\backup.ps1 -Status    when was the last one
param([switch]$Status)
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
if ($Status) { & $python -m src.ops.backup --status } else { & $python -m src.ops.backup }
