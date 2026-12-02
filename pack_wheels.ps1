<#
  pack_wheels.ps1 - fetch Linux aarch64 wheels for the Jetson into vendor\wheels.

  The Jetson is fully offline, so every Python dependency has to arrive as a
  wheel built for aarch64 + the Jetson's Python version. This script asks pip
  for exactly that (it never builds anything and never installs locally):

      pip download -r requirements-jetson.txt ^
          --platform manylinux_2_28_aarch64 --platform manylinux_2_17_aarch64 ^
          --platform manylinux2014_aarch64 ^
          --implementation cp --python-version 310 --abi cp310 --abi abi3 ^
          --only-binary=:all: -d vendor\wheels

  Usage:
    .\pack_wheels.ps1                    # JetPack 6 = Ubuntu 22.04 / Python 3.10
    .\pack_wheels.ps1 -PyTag 38          # JetPack 5 = Python 3.8
    .\pack_wheels.ps1 -Index 'https://pypi.tuna.tsinghua.edu.cn/simple'
    .\pack_wheels.ps1 -WithOpusPyTorch   # NOT for Jetson: no aarch64 torch here

  Output: vendor\wheels\*.whl  (roughly 250-350 MB, dominated by opencv,
  ctranslate2, scipy, numpy and sherpa-onnx).

  If the run fails on one package, that package has no aarch64 wheel for the
  requested Python version; the error names it. opencv-python is the only one
  with a plausible fallback: without it, install JetPack's python3-opencv
  (apt) and the venv still sees it because jetson_setup.sh creates the venv
  with --system-site-packages.
#>
[CmdletBinding()]
param(
    [string]$PyTag = '310',
    [string]$Index = 'https://pypi.tuna.tsinghua.edu.cn/simple',
    [string]$Python,
    [string]$OutDir,
    [switch]$Clean
)

$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
Set-Location $root

if (-not $OutDir) { $OutDir = Join-Path $root 'vendor\wheels' }
if (-not (Test-Path -LiteralPath $OutDir)) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}
if ($Clean) {
    Get-ChildItem -LiteralPath $OutDir -Filter *.whl | Remove-Item -Force
}

# Prefer the project venv: it already has a recent pip.
if (-not $Python) {
    $venvPy = Join-Path $root '.venv\Scripts\python.exe'
    $Python = if (Test-Path -LiteralPath $venvPy) { $venvPy } else { 'python' }
}
& $Python -m pip --version
if ($LASTEXITCODE -ne 0) { throw "pip not usable through '$Python'" }
Write-Host ("python  : {0}" -f (& $Python -c 'import sys; print(sys.version.split()[0])'))

$commonArgs = @(
    '-m', 'pip', 'download',
    '-i', $Index,
    '--only-binary=:all:',
    '--platform', 'manylinux_2_28_aarch64',
    '--platform', 'manylinux_2_17_aarch64',
    '--platform', 'manylinux2014_aarch64',
    '--implementation', 'cp',
    '--python-version', $PyTag,
    '--abi', "cp$PyTag",
    '--abi', 'abi3',
    '-d', $OutDir
)

Write-Host "`n=== runtime wheels (aarch64, cp$PyTag) ==="
& $Python @commonArgs -r (Join-Path $root 'requirements-jetson.txt')
$runtimeOk = ($LASTEXITCODE -eq 0)

if (-not $runtimeOk) {
    Write-Warning 'full resolve failed - retrying without opencv-python'
    $tmp = Join-Path $env:TEMP "req-jetson-noopencv-$PID.txt"
    Get-Content -LiteralPath (Join-Path $root 'requirements-jetson.txt') |
        Where-Object { $_ -notmatch '^\s*opencv-python' } |
        Set-Content -LiteralPath $tmp -Encoding ascii
    & $Python @commonArgs -r $tmp
    Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
    if ($LASTEXITCODE -ne 0) {
        throw ('wheel download failed. If one package is named in the error above, it has no ' +
               "aarch64 cp$PyTag wheel; check -PyTag against the Jetson's python3 -V.")
    }
    Write-Warning ('opencv-python is NOT bundled. On the Jetson you then need a system cv2 ' +
                   '(apt python3-opencv) - the venv sees it via --system-site-packages.')
}

Write-Host "`n=== bootstrap wheels (pip / setuptools / wheel / virtualenv) ==="
& $Python @commonArgs --no-deps 'pip' 'setuptools' 'wheel'
& $Python @commonArgs 'virtualenv'

# Dependencies that only exist on Python < 3.11 (environment markers). pip
# evaluates markers against the interpreter RUNNING pip, not --python-version,
# so on a Python 3.12 host these are silently skipped and the Jetson (3.10)
# fails with "No matching distribution found for tomli>=1.1.0".
Write-Host "`n=== py<3.11 marker extras ==="
& $Python @commonArgs --no-deps 'tomli' 'exceptiongroup' 'typing_extensions'

# ---- report --------------------------------------------------------------
$whl = @(Get-ChildItem -LiteralPath $OutDir -Filter *.whl)
$bytes = ($whl | Measure-Object -Property Length -Sum).Sum
if (-not $bytes) { $bytes = 0 }
Write-Host ("`n{0} wheel(s), {1:N1} MB total -> {2}" -f $whl.Count, ($bytes / 1MB), $OutDir)

$names = @($whl | ForEach-Object { $_.Name })
$wanted = [ordered]@{
    'sherpa_onnx'   = 'sherpa_onnx'
    'ctranslate2'   = 'ctranslate2'
    'transformers'  = 'transformers'
    'numpy'         = 'numpy'
    'scipy'         = 'scipy'
    'sounddevice'   = 'sounddevice'
    'sentencepiece' = 'sentencepiece'
    'pillow'        = 'pillow'
    'opencv-python' = 'opencv_python'
}
$missing = @()
foreach ($label in $wanted.Keys) {
    $prefix = $wanted[$label]
    if (-not ($names | Where-Object { $_ -like "$prefix-*" })) { $missing += $label }
}
if ($missing.Count -gt 0) {
    Write-Warning ("not found in vendor\wheels: {0}" -f ($missing -join ', '))
} else {
    Write-Host 'all required packages present'
}
Write-Host "`nnext: .\deploy_to_jetson.ps1     (vendor\ is packed automatically)"
