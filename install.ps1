# Photo People installer (Windows). Run from this folder:
#   powershell -ExecutionPolicy Bypass -File install.ps1
# Optional: -NoGpu   never use the graphics card (choose this if your PC has ever crashed under heavy graphics load)
#           -NoShortcut   skip the desktop shortcut
param([switch]$NoGpu, [switch]$NoShortcut)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Python 3.10 - 3.13
$py = $null
foreach ($c in @("py -3.12", "py -3.11", "py -3.13", "py -3.10", "python")) {
    $exe, $arg = $c.Split(" ", 2)
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
    $v = cmd /c "$c -c ""import sys; print('%d.%d' % sys.version_info[:2])"" 2>nul"   # cmd: a missing version is not an error here
    if ($LASTEXITCODE -eq 0 -and $v -match '^3\.(1[0-3])$') { $py = $c; break }
}
if (-not $py) {
    Write-Host "Python 3.10-3.13 is needed. Install it with:  winget install -e --id Python.Python.3.12   then run this again." -ForegroundColor Yellow
    exit 1
}
Write-Host "Using Python $v ($py)"

# 2. A private Python environment with the packages
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    $exe, $arg = $py.Split(" ", 2)
    & $exe $(if ($arg) { $arg }) -m venv .venv
    if ($LASTEXITCODE) { throw "could not create .venv" }
}
& .venv\Scripts\python.exe -m pip install --disable-pip-version-check -q --upgrade pip
& .venv\Scripts\python.exe -m pip install --disable-pip-version-check -q -r requirements.txt
if ($LASTEXITCODE) { throw "package install failed" }

# 3. The face models (InsightFace buffalo_l: free for non-commercial use only), checked against known fingerprints
$models = @{ "det_10g.onnx" = "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91";
             "w600k_r50.onnx" = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43" }
New-Item -ItemType Directory -Force models | Out-Null
$missing = $models.Keys | Where-Object { -not (Test-Path "models\$_") -or (Get-FileHash "models\$_").Hash -ne $models[$_].ToUpper() }
if ($missing) {
    $zip = Join-Path $env:TEMP "buffalo_l.zip"
    Write-Host "Downloading the face models (about 280 MB)..."
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip" -OutFile $zip
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $z = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        foreach ($e in $z.Entries) {
            if ($models.ContainsKey($e.Name)) { [IO.Compression.ZipFileExtensions]::ExtractToFile($e, (Join-Path $PWD "models\$($e.Name)"), $true) }
        }
    } finally { $z.Dispose(); Remove-Item $zip }
    foreach ($m in $models.Keys) {
        if ((Get-FileHash "models\$m").Hash -ne $models[$m].ToUpper()) { Remove-Item "models\$m"; throw "models\$m did not download correctly; run install.ps1 again" }
    }
}
Write-Host "Face models OK"

# 4. Settings
New-Item -ItemType Directory -Force data | Out-Null
if ($NoGpu) { & .venv\Scripts\python.exe -c "import config; s = config.load(); s['use_gpu'] = False; config.save(s)" }

# 5. Desktop shortcut
if (-not $NoShortcut) {
    $lnk = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath("Desktop")) "Photo People.lnk"))
    $lnk.TargetPath = Join-Path $PWD "Start Photo People.bat"
    $lnk.WorkingDirectory = $PWD.Path
    $lnk.IconLocation = (Join-Path $PWD "icon.ico")
    $lnk.WindowStyle = 7   # minimised: the window only keeps the app running
    $lnk.Save()
    Write-Host "Desktop shortcut 'Photo People' created"
}
Write-Host "Done. Start it with 'Start Photo People.bat' (or the desktop shortcut), then add your folders." -ForegroundColor Green
