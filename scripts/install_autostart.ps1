# Optional: start everything by itself one minute after you sign in to Windows (a scheduled task named RoadSignMLOps).
# Docker Desktop must also start at sign-in: Docker Desktop > Settings > General > "Start Docker Desktop when you sign in".
# Everything together needs about 2 GB of memory plus the worker, so only do this if you want the schedules to run unattended.
#
#   .\scripts\install_autostart.ps1        switch it on
#   .\scripts\uninstall_autostart.ps1      switch it off
$root = Split-Path -Parent $PSScriptRoot
$script = Join-Path $root "scripts\start_all.ps1"
$argument = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`" -NoBrowser -WaitForDocker"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $argument -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$trigger.Delay = "PT1M"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName "RoadSignMLOps" -Action $action -Trigger $trigger -Settings $settings -Description "Starts the road-sign MLOps stack and its pipeline worker at sign-in" -Force | Out-Null
Write-Host "Done. The stack will start one minute after you sign in. To switch it off:  .\scripts\uninstall_autostart.ps1" -ForegroundColor Green
