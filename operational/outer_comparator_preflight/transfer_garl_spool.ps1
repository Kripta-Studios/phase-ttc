[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Spool,
    [Parameter(Mandatory = $true)][string]$HostSpec,
    [Parameter(Mandatory = $true)][int]$Port,
    [Parameter(Mandatory = $true)][string]$IdentityFile,
    [string]$RemoteDir = "/workspace/phase-ttc/garl/train",
    [int]$PollSeconds = 2
)

$ErrorActionPreference = "Stop"

function Invoke-Ssh([string]$Command) {
    & ssh -o BatchMode=yes -o ServerAliveInterval=30 -i $IdentityFile -p $Port $HostSpec $Command
    if ($LASTEXITCODE -ne 0) {
        throw "ssh failed with exit code $LASTEXITCODE"
    }
}

function Get-RemoteSha([string]$Path) {
    $lines = @(& ssh -o BatchMode=yes -o ServerAliveInterval=30 -i $IdentityFile -p $Port $HostSpec "if test -f '$Path'; then sha256sum '$Path' | cut -d' ' -f1; fi")
    if ($LASTEXITCODE -ne 0) {
        throw "remote sha probe failed for $Path"
    }
    if ($lines.Count -eq 0) { return "" }
    return ([string]$lines[0]).Trim().ToLowerInvariant()
}

if (-not (Test-Path -LiteralPath $Spool -PathType Container)) {
    throw "spool does not exist: $Spool"
}
if (-not (Test-Path -LiteralPath $IdentityFile -PathType Leaf)) {
    throw "identity file does not exist"
}

Invoke-Ssh "mkdir -p '$RemoteDir'"

while ($true) {
    $receipts = @(Get-ChildItem -LiteralPath $Spool -Filter "shard-*.json" -File | Sort-Object Name)
    if ($receipts.Count -eq 0) {
        Start-Sleep -Seconds $PollSeconds
        continue
    }

    foreach ($receiptFile in $receipts) {
        $receipt = Get-Content -Raw -LiteralPath $receiptFile.FullName | ConvertFrom-Json
        foreach ($field in @("status", "rows", "start", "stop", "bytes", "sha256", "tokens_sha256")) {
            if ($null -eq $receipt.$field -or [string]::IsNullOrWhiteSpace([string]$receipt.$field)) {
                throw "$($receiptFile.Name) is missing $field"
            }
        }
        if ($receipt.status -ne "COMPLETE") {
            throw "$($receiptFile.Name) is not COMPLETE"
        }

        $npzName = [IO.Path]::ChangeExtension($receiptFile.Name, ".npz")
        $npzPath = Join-Path $Spool $npzName
        if (-not (Test-Path -LiteralPath $npzPath -PathType Leaf)) {
            throw "$npzName is missing after its receipt was published"
        }
        $item = Get-Item -LiteralPath $npzPath
        if ($item.Length -ne [long]$receipt.bytes) {
            throw "$npzName byte count differs from receipt"
        }
        $localSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $npzPath).Hash.ToLowerInvariant()
        if ($localSha -ne ([string]$receipt.sha256).ToLowerInvariant()) {
            throw "$npzName SHA-256 differs from receipt"
        }

        $remoteNpz = "$RemoteDir/$npzName"
        if ((Get-RemoteSha $remoteNpz) -ne $localSha) {
            & scp -q -P $Port -i $IdentityFile -- $npzPath "${HostSpec}:$remoteNpz.part"
            if ($LASTEXITCODE -ne 0) { throw "scp failed for $npzName" }
            if ((Get-RemoteSha "$remoteNpz.part") -ne $localSha) {
                Invoke-Ssh "rm -f '$remoteNpz.part'"
                throw "remote part SHA-256 differs for $npzName"
            }
            Invoke-Ssh "mv -f '$remoteNpz.part' '$remoteNpz'"
        }

        $remoteReceipt = "$RemoteDir/$($receiptFile.Name)"
        & scp -q -P $Port -i $IdentityFile -- $receiptFile.FullName "${HostSpec}:$remoteReceipt.part"
        if ($LASTEXITCODE -ne 0) { throw "scp failed for $($receiptFile.Name)" }
        Invoke-Ssh "mv -f '$remoteReceipt.part' '$remoteReceipt'"
        if ((Get-RemoteSha $remoteNpz) -ne $localSha) {
            throw "published remote SHA-256 differs for $npzName"
        }

        Remove-Item -LiteralPath $npzPath, $receiptFile.FullName
        Write-Output "UPLOAD_OK $npzName $($item.Length) $localSha"
    }
}
