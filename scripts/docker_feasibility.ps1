# Phase 12 - can this laptop run Docker?  READ-ONLY: it only looks, it changes nothing.
# Run from the project folder:   powershell -ExecutionPolicy Bypass -File scripts\docker_feasibility.ps1
# It prints a report and also saves it to artifacts\reports\docker_feasibility.txt

$ErrorActionPreference = "Continue"
$lines = New-Object System.Collections.Generic.List[string]
function Say([string]$text) { $script:lines.Add($text); Write-Host $text }
function Verdict([string]$level, [string]$text) { Say ("[{0}] {1}" -f $level, $text) }
function Clean([string]$s) { if ($null -eq $s) { return "" } return ($s -replace "`0", "").Trim() }

Say "Docker feasibility check  -  $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
Say "----------------------------------------------------------------"

# 1. Windows
$os = Get-CimInstance Win32_OperatingSystem
$build = [int]$os.BuildNumber
Say ("Windows : {0}  (version {1}, build {2}, {3})" -f $os.Caption, $os.Version, $build, $os.OSArchitecture)
$isHome = $os.Caption -match "Home"
if ($build -ge 19041) { Verdict "OK" "Windows build $build supports WSL 2 (needs 19041 or newer)." }
else { Verdict "BLOCK" "Windows build $build is too old for WSL 2 (needs 19041 = version 2004). Run Windows Update first." }
if ($isHome) { Verdict "INFO" "Windows Home: Docker must use the WSL 2 engine (this is the normal route anyway)." }

# 2. Memory
$cs = Get-CimInstance Win32_ComputerSystem
$ramGB = [math]::Round($cs.TotalPhysicalMemory / 1GB, 1)
$freeGB = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
Say ("Memory  : {0} GB installed, {1} GB free right now" -f $ramGB, $freeGB)
# an "8 GB" laptop reports about 7.9 GB (part is reserved for the graphics chip), so 7 GB is the line
if ($ramGB -ge 15) { Verdict "OK" "RAM is comfortable for Docker." }
elseif ($ramGB -ge 7) { Verdict "WARN" "About 8 GB is tight: Docker's engine takes 1.5-3 GB. Close browsers and the training servers while containers run; the plan caps container memory." }
else { Verdict "BLOCK" "Less than 7 GB RAM: Docker Desktop is not realistic." }
if ($freeGB -lt 2) { Verdict "WARN" "Only $freeGB GB of memory is free right now; close programs before starting Docker." }

# 3. CPU virtualisation
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Say ("CPU     : {0}" -f $cpu.Name.Trim())
Say ("Virtualisation enabled in firmware: {0}   SLAT: {1}" -f $cpu.VirtualizationFirmwareEnabled, $cpu.SecondLevelAddressTranslationExtensions)
$hypervisorPresent = $cs.HypervisorPresent
if ($cpu.VirtualizationFirmwareEnabled -or $hypervisorPresent) { Verdict "OK" "Virtualisation is available (firmware flag or a hypervisor is already running)." }
else { Verdict "BLOCK" "Virtualisation is off. Enable 'Intel Virtualization Technology (VT-x)' in the BIOS/UEFI setup, then run this check again." }

# 4. Disks
Say ""
Say "Disks:"
$disks = Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3"
foreach ($d in $disks) {
    Say ("  {0}  {1} GB total, {2} GB free" -f $d.DeviceID, [math]::Round($d.Size / 1GB, 1), [math]::Round($d.FreeSpace / 1GB, 1))
}
$c = $disks | Where-Object { $_.DeviceID -eq "C:" }
$cFree = if ($c) { [math]::Round($c.FreeSpace / 1GB, 1) } else { 0 }
$best = $disks | Sort-Object FreeSpace -Descending | Select-Object -First 1
if ($cFree -ge 30) { Verdict "OK" "C: has $cFree GB free: Docker's default location works." }
elseif ($cFree -ge 12) { Verdict "WARN" "C: has $cFree GB free. Possible but tight; the plan moves Docker's data to $($best.DeviceID) to protect C:." }
else { Verdict "WARN" "C: has only $cFree GB free. Docker's data must be moved to $($best.DeviceID) ($([math]::Round($best.FreeSpace / 1GB, 1)) GB free) before installing." }

# 5. Windows features (needs an administrator window; skipped otherwise)
Say ""
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if ($admin) {
    Say "Windows features:"
    foreach ($f in "Microsoft-Windows-Subsystem-Linux", "VirtualMachinePlatform", "Microsoft-Hyper-V-All") {
        $s = Get-WindowsOptionalFeature -Online -FeatureName $f -ErrorAction SilentlyContinue
        Say ("  {0,-38} {1}" -f $f, $(if ($s) { $s.State } else { "not available" }))
    }
} else { Say "Windows features: skipped (open PowerShell as Administrator to list them; not required)." }

# 6. WSL
Say ""
Say "WSL:"
$wsl = Get-Command wsl.exe -ErrorAction SilentlyContinue
if ($wsl) {
    $l = (& wsl.exe -l -v 2>&1) | ForEach-Object { Clean $_ } | Where-Object { $_ }
    if (($l -join " ") -match "Usage" -or $l.Count -eq 0) {
        Verdict "INFO" "WSL is not set up yet (wsl.exe exists but no WSL 2 is installed). Docker Desktop or 'wsl --install --no-distribution' adds it; one restart is needed."
    } else {
        foreach ($row in $l) { Say ("  {0}" -f $row) }
        Verdict "INFO" "WSL is set up."
    }
} else { Verdict "INFO" "WSL is not installed yet (Docker Desktop's installer can add it; it needs one restart)." }

# 7. Docker
Say ""
Say "Docker:"
$docker = Get-Command docker -ErrorAction SilentlyContinue
if ($docker) {
    Say ("  {0}" -f (Clean ((& docker --version 2>&1) -join " ")))
    $info = (& docker info --format "engine {{.ServerVersion}}, {{.MemTotal}} bytes memory, {{.NCPU}} CPUs, root {{.DockerRootDir}}" 2>&1) -join " "
    Say ("  {0}" -f (Clean $info))
} else { Say "  not installed." }

# 8. What the project would need
Say ""
Say "Project footprint:"
function SizeOf([string]$p) {
    if (-not (Test-Path $p)) { return $null }
    $sum = (Get-ChildItem $p -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
    return [math]::Round($sum / 1GB, 2)
}
foreach ($p in ".venv", "runs", "artifacts", "mlruns", "data") {
    $g = SizeOf $p
    if ($null -ne $g) { Say ("  {0,-12} {1} GB" -f $p, $g) }
}
Say "  Expected Docker use: about 5-8 GB for the images (CPU-only PyTorch is the big part) plus the model cache."

Say ""
$block = ($lines | Where-Object { $_ -like "[[]BLOCK]*" }).Count
$warn = ($lines | Where-Object { $_ -like "[[]WARN]*" }).Count
if ($block -gt 0) { Say "RESULT: BLOCKED - fix the [BLOCK] lines above first." }
elseif ($warn -gt 0) { Say "RESULT: POSSIBLE - works with the precautions in the [WARN] lines." }
else { Say "RESULT: READY - Docker can be installed and used as planned." }

$out = Join-Path (Get-Location) "artifacts\reports"
if (-not (Test-Path $out)) { New-Item -ItemType Directory -Path $out -Force | Out-Null }
$lines | Set-Content -Path (Join-Path $out "docker_feasibility.txt") -Encoding UTF8
Say ""
Say "Saved to artifacts\reports\docker_feasibility.txt"
