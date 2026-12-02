<#
  pack_deploy.ps1 - build the Jetson deployment tarball (Windows side).

  Only what the Jetson actually needs is packed:
    code      a_line/ b_line/ scripts/ tests/ tools/ documents/
    launchers run_mic.sh run_pipeline.py selftest.py activate.sh
              requirements-desktop.txt requirements-jetson.txt README.md
              .gitignore .gitattributes
    models    models/opus-mt-en-zh-ct2                          (~ 80 MB, MT int8)
              models/sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06 (~ 68 MB, ASR)
              models/sherpa-onnx-online-punct-en-2024-08-06      (~ 36 MB, punctuation)
    vendor    vendor/ (aarch64 wheels from pack_wheels.ps1, optional font/debs)
              -> the Jetson installs Python packages with --no-index, no network

  Deliberately excluded:
    .venv/ .git/ __pycache__/ .pytest_cache/ *.pyc
    models/opus-mt-en-zh                      1.4 GB float model, superseded by ct2
    models/sherpa-onnx-streaming-zipformer-en-2023-06-26   320 MB, old model
    models/*.tar.bz2                          source archives
    video_test/ runs/ run*.json               test media and run logs

  Usage (from anywhere):
    .\pack_deploy.ps1                  # -> dist\subtitles_deploy.tar.gz
    .\pack_deploy.ps1 -NoCompress      # -> dist\subtitles_deploy.tar (faster, bigger)

  Run .\pack_wheels.ps1 first, otherwise the package has no wheels and the
  Jetson cannot install its dependencies without network access.

  If PowerShell blocks the script:
    powershell -ExecutionPolicy Bypass -File .\pack_deploy.ps1
#>
[CmdletBinding()]
param(
    [string]$OutFile,
    [switch]$NoCompress
)

# 'Continue' on purpose: under 'Stop', native commands (tar/ssh/scp) that write
# to stderr raise NativeCommandError even when they exit 0. We check exit codes.
$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
Set-Location $root

$items = @(
    'README.md', '.gitignore', '.gitattributes',
    'run_mic.sh', 'run_pipeline.py', 'selftest.py', 'activate.sh',
    'requirements-desktop.txt', 'requirements-jetson.txt',
    'a_line', 'b_line', 'scripts', 'tests', 'tools', 'documents',
    'models/opus-mt-en-zh-ct2',
    'models/sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06',
    'models/sherpa-onnx-online-punct-en-2024-08-06'
)

$missing = @($items | Where-Object { -not (Test-Path -LiteralPath $_) })
if ($missing.Count -gt 0) {
    throw "These required paths are missing: $($missing -join ', ')"
}

if (Test-Path -LiteralPath 'vendor') {
    $whl = @(Get-ChildItem -LiteralPath 'vendor\wheels' -Filter *.whl -ErrorAction SilentlyContinue)
    if ($whl.Count -eq 0) {
        throw ('vendor\ exists but vendor\wheels has no wheels - run .\pack_wheels.ps1 first, ' +
               'otherwise the Jetson cannot install its dependencies offline.')
    }
    $whlMB = [math]::Round((($whl | Measure-Object Length -Sum).Sum) / 1MB, 1)
    Write-Host ("vendor  : {0} wheel(s), {1} MB" -f $whl.Count, $whlMB)
    $items += 'vendor'
} else {
    Write-Warning ('no vendor\ folder: the package will NOT contain Python wheels, so ' +
                   'jetson_setup.sh deps-offline cannot work. Run .\pack_wheels.ps1 first.')
}

$dist = Join-Path $root 'dist'
if (-not (Test-Path -LiteralPath $dist)) {
    New-Item -ItemType Directory -Path $dist | Out-Null
}
if (-not $OutFile) {
    $ext = if ($NoCompress) { '.tar' } else { '.tar.gz' }
    $OutFile = Join-Path $dist "subtitles_deploy$ext"
}
if (Test-Path -LiteralPath $OutFile) { Remove-Item -LiteralPath $OutFile -Force }

$tarArgs = @('-c')
if (-not $NoCompress) { $tarArgs += '-z' }
$tarArgs += @('-f', $OutFile)
# skip compiled artifacts wherever they appear
$tarArgs += @('--exclude=*__pycache__*', '--exclude=*.pyc', '--exclude=.DS_Store')
$tarArgs += $items

Write-Host "packing into $OutFile ..."
& tar @tarArgs
if ($LASTEXITCODE -ne 0) { throw "tar failed with exit code $LASTEXITCODE" }

$len = (Get-Item -LiteralPath $OutFile).Length
$mb = [math]::Round($len / 1MB, 1)
Write-Host ("package: {0}  ({1} MB)" -f $OutFile, $mb)

# 32 MB parts: a single big scp dies with "Connection reset" around 100 MB on
# the USB NCM link, so the uploader splits by default.
$parts = [math]::Ceiling($len / (32MB))
Write-Host ("transfer: {0} part(s) of <=32 MB with .\deploy_to_jetson.ps1" -f $parts)

if ($len -gt 800MB) {
    Write-Warning ("package is larger than the expected ~450-550 MB (code + models + wheels); " +
                   "check that models/opus-mt-en-zh (1.4 GB) did not get pulled in.")
}
