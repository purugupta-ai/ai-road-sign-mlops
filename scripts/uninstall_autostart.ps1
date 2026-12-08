# Switches off the start at sign-in (removes the scheduled task RoadSignMLOps). Nothing else changes.
Unregister-ScheduledTask -TaskName "RoadSignMLOps" -Confirm:$false -ErrorAction SilentlyContinue
Write-Host "The automatic start at sign-in is off." -ForegroundColor Green
