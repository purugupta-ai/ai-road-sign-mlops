# Runs the backup by itself every Sunday at 20:00 (a scheduled task named RoadSignBackup). The E: drive must be connected then;
# if it is not, the task simply reports that and tries again next week. Backup folder and contents: configs\backup_config.yaml
#
#   .\scripts\schedule_backup.ps1            switch the weekly backup on
#   .\scripts\schedule_backup.ps1 -Remove    switch it off
param([switch]$Remove)
if ($Remove) {
    Unregister-ScheduledTask -TaskName "RoadSignBackup" -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "The weekly backup is switched off." -ForegroundColor Green
    exit 0
}
$root = Split-Path -Parent $PSScriptRoot
$script = Join-Path $root "scripts\backup.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`"" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At "20:00"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 2)
Register-ScheduledTask -TaskName "RoadSignBackup" -Action $action -Trigger $trigger -Settings $settings -Description "Weekly backup of the road-sign MLOps project (MLflow, models, reports, DVC data)" -Force | Out-Null
Write-Host "Done. The backup runs every Sunday at 20:00 (or at the next start if the laptop was off). Switch off:  .\scripts\schedule_backup.ps1 -Remove" -ForegroundColor Green
