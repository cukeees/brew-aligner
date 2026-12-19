# Brew - fast lyric timing: downloads the pack (Python + models, a few GB), unpacks it and starts the helper.
# Run from Brew's setup (the tick box) or from the Start menu ("Brew - add fast lyric timing").
#   -Remove   takes it off this PC again
#   -Force    install even without an NVIDIA graphics card (it then runs on the processor, slowly)
#   -NoPause  don't wait for a key at the end (used by Brew's setup)
param(
  [string]$Base = 'https://cukees.com/fast-lyrics',
  [string]$CodeDir = $PSScriptRoot,
  [switch]$Remove, [switch]$Force, [switch]$NoPause
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$data = Join-Path $env:LOCALAPPDATA 'Brew\FastLyrics'
$pack = Join-Path $data 'pack'
$dl = Join-Path $data 'download'
$lnk = Join-Path ([Environment]::GetFolderPath('Startup')) 'Brew fast lyric timing.lnk'
$tar = Join-Path $env:SystemRoot 'System32\tar.exe'
$curl = Join-Path $env:SystemRoot 'System32\curl.exe'
$port = 47811

function Say($t, $c = 'Gray') { Write-Host $t -ForegroundColor $c }
function Done($code, $t, $c = 'Yellow') {
  Write-Host ''
  if ($t) { Say $t $c }
  if (-not $NoPause) { Write-Host ''; Read-Host 'Press Enter to close' | Out-Null }
  exit $code
}
function Stop-Helper {
  try { & $curl -s -m 3 -X POST "http://127.0.0.1:$port/quit" 2>$null | Out-Null } catch {}
  Start-Sleep -Milliseconds 800
}
function Helper-Up {
  try { $r = & $curl -s -m 2 "http://127.0.0.1:$port/status" 2>$null; return ($r -match 'brew-fast') } catch { return $false }
}

Write-Host ''
Say '  Brew - fast lyric timing' 'Magenta'
Say '  Times every word of a song in about half a minute, on this PC''s graphics card.'
Write-Host ''

if ($Remove) {
  Stop-Helper
  Remove-Item $lnk -Force -ErrorAction SilentlyContinue
  foreach ($d in @($pack, $dl)) { if (Test-Path $d) { Remove-Item $d -Recurse -Force -ErrorAction SilentlyContinue } }
  Remove-Item (Join-Path $data 'log.txt'), (Join-Path $data 'log.txt.old') -Force -ErrorAction SilentlyContinue
  Remove-Item 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\BrewFastLyrics' -Recurse -Force -ErrorAction SilentlyContinue
  Done 0 '  Fast lyric timing was removed from this PC. Brew''s normal word timing still works.' 'Green'
}

if (-not (Test-Path $tar) -or -not (Test-Path $curl)) { Done 5 '  This needs Windows 10 (2018 or newer) or Windows 11.' }
if (-not (Test-Path (Join-Path $CodeDir 'brew_fast.py'))) { Done 6 '  Part of Brew is missing. Install Brew again from cukees.com, then try once more.' }

$gpu = $null
try { $gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA' } | Select-Object -First 1 } catch {}
if ($gpu) { Say ("  Graphics card: " + $gpu.Name) 'Green' }
elseif (-not $Force) { Done 2 '  This PC has no NVIDIA graphics card, and fast lyric timing needs one. Nothing was downloaded. Brew''s normal word timing still works here.' }
else { Say '  No NVIDIA graphics card found: it will run on the processor, which is slow.' 'Yellow' }

Say '  Looking up the download...'
$m = $null
try { $m = (& $curl -fsSL -m 60 "$Base/pack.json") -join "`n" | ConvertFrom-Json } catch {}
if (-not $m -or -not $m.parts) { Done 3 '  Couldn''t reach cukees.com. Check the internet connection and try again.' }

$have = $null
try { $have = (Get-Content (Join-Path $pack 'pack.json') -Raw | ConvertFrom-Json).pack } catch {}
if ($have -ne $m.pack -or -not (Test-Path (Join-Path $pack 'python\pythonw.exe'))) {
  $need = [double]$m.total + [double]$m.unpacked + 1GB
  $free = (Get-PSDrive -Name $data.Substring(0, 1)).Free
  if ($free -lt $need) { Done 4 ("  Not enough room on drive {0}: this needs {1:n0} GB free while it installs ({2:n0} GB stay in use afterwards)." -f $data.Substring(0, 1), ($need / 1GB), ([double]$m.unpacked / 1GB)) }

  New-Item -ItemType Directory -Force $dl | Out-Null
  # pieces of an older pack that never finished are in the way: they go
  $want = @($m.parts | ForEach-Object { $_.name })
  Get-ChildItem $dl -File -ErrorAction SilentlyContinue | Where-Object { $want -notcontains $_.Name } | Remove-Item -Force -ErrorAction SilentlyContinue
  $n = @($m.parts).Count; $i = 0
  Say ("  Downloading {0:n1} GB in {1} pieces. You can keep using the PC; if the connection drops, run this again and it carries on." -f ([double]$m.total / 1GB), $n)
  foreach ($p in $m.parts) {
    $i++; $f = Join-Path $dl $p.name; $ok = $false
    for ($try = 1; $try -le 6 -and -not $ok; $try++) {
      if ((Test-Path $f) -and (Get-Item $f).Length -eq [long]$p.size) {
        if ((Get-FileHash $f -Algorithm SHA256).Hash -eq $p.sha256) { $ok = $true; break }
        Remove-Item $f -Force
      }
      elseif ((Test-Path $f) -and (Get-Item $f).Length -gt [long]$p.size) { Remove-Item $f -Force }
      Write-Host ("  Piece {0} of {1}" -f $i, $n)
      & $curl -fL -C - --connect-timeout 30 --progress-bar -o $f "$Base/$($p.name)"
      if ($LASTEXITCODE -ne 0) { Start-Sleep -Seconds (3 * $try) }
    }
    if (-not $ok -and (Test-Path $f) -and (Get-Item $f).Length -eq [long]$p.size -and (Get-FileHash $f -Algorithm SHA256).Hash -eq $p.sha256) { $ok = $true }
    if (-not $ok) { Done 3 '  The download kept failing. Run this again later: the pieces you already have are kept.' }
  }

  Say '  Unpacking (a few minutes)...'
  Stop-Helper
  if (Test-Path $pack) { Remove-Item $pack -Recurse -Force }
  New-Item -ItemType Directory -Force $pack | Out-Null
  $list = (@($m.parts) | ForEach-Object { '"' + (Join-Path $dl $_.name) + '"' }) -join ' '
  cmd /c "type $list 2>nul | `"$tar`" -xzf - -C `"$pack`""
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $pack 'python\pythonw.exe'))) {
    Remove-Item $pack -Recurse -Force -ErrorAction SilentlyContinue
    Done 7 '  Unpacking failed (the lines above say which files). If the drive is full, make room and run this again; the downloaded pieces are kept. Otherwise please send the lines above to discord.gg/cukees.'
  }
  Remove-Item $dl -Recurse -Force -ErrorAction SilentlyContinue
}
else { Say '  Already downloaded on this PC.' 'Green' }

Say '  Checking the graphics card can be used...'
$py = Join-Path $pack 'python\python.exe'
$cuda = ''
try { $cuda = (& $py -c "import torch; print('yes ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no')" 2>$null | Select-Object -Last 1) } catch {}
if ($cuda -like 'yes*') { Say ("  Ready on: " + $cuda.Substring(4)) 'Green' }
elseif ($gpu) { Say '  The graphics card didn''t answer. Update the NVIDIA driver (nvidia.com/drivers), restart the PC, and it will be used. Until then timing runs on the processor.' 'Yellow' }

$pyw = Join-Path $pack 'python\pythonw.exe'
$script = Join-Path $CodeDir 'brew_fast.py'
$sh = New-Object -ComObject WScript.Shell
$s = $sh.CreateShortcut($lnk)
$s.TargetPath = $pyw; $s.Arguments = '"' + $script + '"'; $s.WorkingDirectory = $CodeDir
$s.Description = 'Brew fast lyric timing (waits quietly until Brew asks)'; $s.Save()
# listed under Windows' "Installed apps", so it can be taken off again without removing Brew
try {
  $k = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\BrewFastLyrics'
  New-Item $k -Force | Out-Null
  Set-ItemProperty $k DisplayName 'Brew fast lyric timing'
  Set-ItemProperty $k Publisher 'Cukees'
  Set-ItemProperty $k DisplayVersion ([string]$m.pack)
  Set-ItemProperty $k InstallLocation $pack
  Set-ItemProperty $k UninstallString ('powershell.exe -NoProfile -ExecutionPolicy Bypass -File "' + (Join-Path $CodeDir 'Get-FastLyrics.ps1') + '" -Remove')
  Set-ItemProperty $k NoModify 1 -Type DWord
  Set-ItemProperty $k NoRepair 1 -Type DWord
  if ($m.unpacked) { Set-ItemProperty $k EstimatedSize ([int]([double]$m.unpacked / 1KB)) -Type DWord }
} catch {}
Stop-Helper
Start-Process -FilePath $pyw -ArgumentList ('"' + $script + '"') -WorkingDirectory $CodeDir
$up = $false
for ($k = 0; $k -lt 30 -and -not $up; $k++) { Start-Sleep -Seconds 1; $up = Helper-Up }
if (-not $up) { Done 8 '  Installed, but the helper didn''t start. Restart the PC; it starts with Windows.' }

Done 0 '  All set. In Brew, open a song and press "Time the words" - or pick a whole album and time it in one go.' 'Green'
