<#
  deploy_to_jetson.ps1 - push the deployment tarball to the Jetson over the
  USB-C (NCM) link and unpack it into /home/nvidia/LeiBei.

  Why the upload is chunked: on the USB NCM link a single scp of ~190 MB
  reliably dies with "Connection reset" after ~100 MB. So the package is cut
  into <=32 MB parts, each part is retried and size-verified on the Jetson,
  then reassembled there with `cat` and validated with `gzip -t`.

  Prerequisites:
    * Jetson booted, USB-C data cable connected (not a charge-only cable),
      wait ~20-30 s for the link to come up
    * Windows OpenSSH client (ssh.exe / scp.exe / ssh-keygen.exe on PATH)
    * the Jetson account is `nvidia` (default on JetPack)

  Usage:
    .\deploy_to_jetson.ps1                       # pack (if needed), upload, unpack
    .\deploy_to_jetson.ps1 -PackOnly             # just build dist\*.tar.gz
    .\deploy_to_jetson.ps1 -SkipPack             # reuse the existing package
    .\deploy_to_jetson.ps1 -SetupKey             # install an ssh key, then exit
    .\deploy_to_jetson.ps1 -HostSpec 'nvidia@192.168.55.1'   # use IPv4 / WiFi
    .\deploy_to_jetson.ps1 -PartMB 16            # smaller parts on a flaky link
    .\deploy_to_jetson.ps1 -KeepParts            # keep the local .part*.bin files

  After a successful run, on the Jetson:
    cd /home/nvidia/LeiBei
    ./scripts/jetson_setup.sh deps      # apt + venv + pip (one-time, needs internet)
    ./scripts/jetson_setup.sh check     # imports, models, audio devices, MT

  If PowerShell blocks the script:
    powershell -ExecutionPolicy Bypass -File .\deploy_to_jetson.ps1
#>
[CmdletBinding()]
param(
    [string]$HostSpec,
    [string]$Package,
    [string]$RemoteStaging = '/home/nvidia',
    [string]$DestDir = '/home/nvidia/LeiBei',
    [int]$PartMB = 32,
    [int]$Retries = 4,
    [switch]$SkipPack,
    [switch]$PackOnly,
    [switch]$SetupKey,
    [switch]$KeepParts
)

# 'Continue' on purpose: under 'Stop', native commands (ssh/scp/tar) that write
# to stderr raise NativeCommandError even when they exit 0. We check exit codes.
$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot

function Write-Step([string]$msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }

# --- 1. target host -------------------------------------------------------
if (-not $HostSpec) {
    $adapter = Get-NetAdapter |
        Where-Object { $_.InterfaceDescription -match 'NCM|RNDIS|USB Ethernet' -and $_.Status -eq 'Up' } |
        Select-Object -First 1
    if (-not $adapter) {
        throw ("No USB NCM/RNDIS adapter is Up. Plug the USB-C data cable into the Jetson, " +
               "wait ~20-30 s, and check `Get-NetAdapter` shows 'UsbNcm Host Device'.")
    }
    # IPv6 link-local with the adapter's scope id is the stable form on this setup.
    $HostSpec = "nvidia@[fe80::1%$($adapter.ifIndex)]"
    Write-Host "adapter : $($adapter.Name)  ($($adapter.InterfaceDescription), ifIndex $($adapter.ifIndex))"
}
Write-Host "target  : $HostSpec"

$sshOpts = @('-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=10',
             '-o', 'StrictHostKeyChecking=accept-new')

function Invoke-Remote([string]$cmd) {
    $out = & ssh @sshOpts $HostSpec $cmd 2>&1
    return @{ Code = $LASTEXITCODE; Out = ($out -join "`n") }
}

# --- 2. reachability ------------------------------------------------------
Write-Step 'checking link'
$r = Invoke-Remote 'echo ok'
if ($r.Code -ne 0 -or $r.Out -notmatch 'ok') {
    Write-Host $r.Out
    throw ("Cannot reach $HostSpec. Check: cable plugged into the Jetson's USB-C *device* port, " +
           "Jetson booted, and try -HostSpec 'nvidia@192.168.55.1' if IPv4 came up instead.")
}
Write-Host 'link OK'

# --- 3. passwordless key (install only if not already working) -----------
$keyPath = Join-Path $HOME '.ssh\id_ed25519'
Write-Step 'checking passwordless login'
$probe = (& ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new `
    $HostSpec 'echo keyed' 2>&1) -join ' '
$keyed = ($LASTEXITCODE -eq 0 -and $probe -match 'keyed')

if (-not $keyed) {
    if (-not (Test-Path -LiteralPath $keyPath)) {
        Write-Step 'creating ssh key'
        New-Item -ItemType Directory -Force -Path (Split-Path $keyPath) | Out-Null
        # -N '""' is the PowerShell way to pass an empty passphrase
        & ssh-keygen -t ed25519 -N '""' -C 'jetson-deploy' -f $keyPath
        if ($LASTEXITCODE -ne 0) { throw 'ssh-keygen failed' }
    }
    Write-Step 'installing public key on the Jetson (asks for the password once)'
    $pub = (Get-Content -LiteralPath "$keyPath.pub" -Raw).Trim()
    $install = "mkdir -p ~/.ssh; chmod 700 ~/.ssh; touch ~/.ssh/authorized_keys; " +
               "chmod 600 ~/.ssh/authorized_keys; " +
               "grep -qxF '$pub' ~/.ssh/authorized_keys || echo '$pub' >> ~/.ssh/authorized_keys"
    & ssh @sshOpts $HostSpec $install
    $probe = (& ssh -o BatchMode=yes -o ConnectTimeout=8 $HostSpec 'echo keyed' 2>&1) -join ' '
    if ($probe -notmatch 'keyed') {
        throw ('passwordless login still fails - install the key manually, then rerun: ' +
               "type `"$keyPath.pub`" | ssh $HostSpec `"cat >> ~/.ssh/authorized_keys`"")
    }
    Write-Host 'passwordless login ready'
}
if ($SetupKey) { Write-Host 'key setup done'; return }

# --- 4. package -----------------------------------------------------------
if (-not $Package) { $Package = Join-Path $root 'dist\subtitles_deploy.tar.gz' }
$needPack = (-not $SkipPack) -or (-not (Test-Path -LiteralPath $Package))
if ($needPack) {
    Write-Step 'packing'
    & (Join-Path $root 'pack_deploy.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'pack_deploy.ps1 failed' }
}
if (-not (Test-Path -LiteralPath $Package)) { throw "package not found: $Package" }
if ($PackOnly) { Write-Host "`npackage ready: $Package"; return }

$pkgName = Split-Path $Package -Leaf
$pkgDir  = Split-Path $Package -Parent
$pkgSize = (Get-Item -LiteralPath $Package).Length
Write-Host ("package : {0}  ({1} MB)" -f $Package, [math]::Round($pkgSize / 1MB, 1))

# --- 5. split into <= PartMB chunks --------------------------------------
Write-Step "splitting into <=$PartMB MB parts"
Get-ChildItem -LiteralPath $pkgDir -Filter "$pkgName.part*.bin" -ErrorAction SilentlyContinue |
    Remove-Item -Force

$chunk = [int64]$PartMB * 1MB
$in = [IO.File]::OpenRead($Package)
try {
    $idx = 0
    while ($true) {
        $buf = New-Object byte[] $chunk
        $read = 0
        while ($read -lt $buf.Length) {
            $n = $in.Read($buf, $read, $buf.Length - $read)
            if ($n -le 0) { break }
            $read += $n
        }
        if ($read -eq 0) { break }
        $name = '{0}.part{1:D3}.bin' -f $pkgName, $idx
        $path = Join-Path $pkgDir $name
        $out = [IO.File]::Create($path)
        try { $out.Write($buf, 0, $read) } finally { $out.Dispose() }
        $idx++
        if ($read -lt $buf.Length) { break }
    }
} finally { $in.Dispose() }

$parts = @(Get-ChildItem -LiteralPath $pkgDir -Filter "$pkgName.part*.bin" | Sort-Object Name)
if ($parts.Count -eq 0) { throw 'splitting produced no parts' }
Write-Host "$($parts.Count) part(s)"

# --- 6. upload, one part at a time, retry + verify -----------------------
Write-Step "uploading to ${HostSpec}:$RemoteStaging/"
foreach ($p in $parts) {
    $ok = $false
    for ($try = 1; $try -le $Retries -and -not $ok; $try++) {
        & scp @sshOpts -o BatchMode=yes "$($p.FullName)" "${HostSpec}:$RemoteStaging/"
        if ($LASTEXITCODE -eq 0) {
            $stat = Invoke-Remote "stat -c %s '$RemoteStaging/$($p.Name)'"
            if ($stat.Code -eq 0 -and $stat.Out.Trim() -match '^\d+$' -and
                [int64]$stat.Out.Trim() -eq $p.Length) {
                $ok = $true
            }
        }
        if (-not $ok) {
            Write-Warning "part $($p.Name) attempt $try/$Retries failed, retrying in 3 s"
            Start-Sleep -Seconds 3
            # nudge a wedged NCM link before retrying
            Invoke-Remote 'true' | Out-Null
        }
    }
    if (-not $ok) { throw "giving up on $($p.Name) after $Retries attempts" }
    Write-Host ("  {0}  {1,6:N1} MB  ok" -f $p.Name, ($p.Length / 1MB))
}

# --- 7. reassemble, verify checksum, unpack ------------------------------
$localHash = (Get-FileHash -LiteralPath $Package -Algorithm SHA256).Hash.ToLower()

Write-Step 'reassembling on the Jetson'
# assemble into a temp name first: if a part is missing, `cat >` must not
# truncate a previously good package on the Jetson
$tmpName = "$pkgName.incoming"
$assemble = "set -e; cd '$RemoteStaging'; " +
            "cat '$pkgName'.part*.bin > '$tmpName'; " +
            "gzip -t '$tmpName'; " +
            "sha256sum '$tmpName' | cut -d' ' -f1; " +
            "ls -l '$tmpName'"
$r = Invoke-Remote $assemble
Write-Host $r.Out
$remoteHash = @($r.Out -split "`n" |
    Where-Object { $_.Trim() -match '^[0-9a-f]{64}$' } |
    ForEach-Object { $_.Trim() }) | Select-Object -First 1
if ($r.Code -ne 0 -or -not $remoteHash) {
    throw 'remote reassembly or gzip integrity check failed - inspect the output above'
}
if ($remoteHash -ne $localHash) {
    throw ("checksum mismatch (local $localHash, remote $remoteHash): a part arrived corrupt. " +
           "Rerun with a smaller -PartMB 16; the uploaded parts stay on the Jetson for reuse.")
}
Write-Host 'sha256 OK'

Write-Step 'unpacking'
$unpack = "set -e; cd '$RemoteStaging'; " +
          "mv -f '$tmpName' '$pkgName'; " +
          "mkdir -p '$DestDir'; " +
          "tar xzf '$pkgName' -C '$DestDir'; " +
          "rm -f '$pkgName'.part*.bin; " +
          "chmod +x '$DestDir/run_mic.sh' 2>/dev/null || true; " +
          "find '$DestDir/scripts' -maxdepth 1 -name '*.sh' -exec chmod +x {} + 2>/dev/null || true; " +
          "echo UNPACKED; du -sh '$DestDir'"
$r = Invoke-Remote $unpack
Write-Host $r.Out
if ($r.Code -ne 0 -or $r.Out -notmatch 'UNPACKED') {
    throw 'remote unpack failed - inspect the output above'
}

# --- 8. local cleanup ----------------------------------------------------
if (-not $KeepParts) {
    $parts | Remove-Item -Force
}

Write-Step 'done'
Write-Host @"
Files are in $DestDir on the Jetson.

Next, on the Jetson (ssh $HostSpec):
  cd $DestDir
  ./scripts/jetson_setup.sh deps     # one-time apt + venv + pip (needs internet)
  ./scripts/jetson_setup.sh check    # imports / models / audio devices / MT
  ./run_mic.sh devices               # list inputs
  ./run_mic.sh                       # live mic -> Kroko ASR -> CT2 MT -> subtitles
"@
