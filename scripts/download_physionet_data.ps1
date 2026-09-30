<#
.SYNOPSIS
    Download the official PhysioNet/CinC Challenge 2019 training corpus.

.DESCRIPTION
    Source (authoritative):
        https://physionet.org/content/challenge-2019/1.0.0/

    Files:
        https://physionet.org/files/challenge-2019/1.0.0/training/training_setA/
        https://physionet.org/files/challenge-2019/1.0.0/training/training_setB/

    The dataset is open access under the ODC Open Database License (ODbL); no
    PhysioNet account, credentialing or terms acceptance is required, and the
    files are served over plain HTTPS.

    PhysioNet publishes no bulk ZIP for this project (the /get-zip/ endpoint
    returns 404), so each patient file is fetched individually. The list of
    files is read from the official directory index rather than assumed from a
    numeric range, so the download reflects whatever the source actually holds.

    Re-runnable and resumable: a patient file that already exists locally with a
    non-zero size is skipped. That also means the three demo .psv files already
    committed to the repository are left untouched.

    This script only downloads. It does not clean, convert or validate content —
    run scripts/validate_physionet_dataset.py for that.

.PARAMETER OutDir
    Destination root. Defaults to <repo>/data/raw. Files land in
    <OutDir>/training_setA and <OutDir>/training_setB.

.PARAMETER Sets
    Which training sets to fetch. Defaults to both.

.PARAMETER Parallel
    Number of concurrent download workers. Default 12.

.PARAMETER Limit
    Fetch at most this many files per set. Intended for smoke-testing the
    script; 0 (default) means no limit.

.PARAMETER Force
    Re-download files that already exist. Off by default so the committed demo
    files and any partial run are preserved.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/download_physionet_data.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/download_physionet_data.ps1 -Sets A -Limit 25
#>

[CmdletBinding()]
param(
    [string]$OutDir,
    [ValidateSet("A", "B")]
    [string[]]$Sets = @("A", "B"),
    [ValidateRange(1, 64)]
    [int]$Parallel = 12,
    [ValidateRange(0, 100000)]
    [int]$Limit = 0,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
[Net.ServicePointManager]::DefaultConnectionLimit = 64

$BaseUrl = "https://physionet.org/files/challenge-2019/1.0.0/training"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (-not $OutDir) { $OutDir = Join-Path $ProjectRoot "data\raw" }

Write-Host "PhysioNet/CinC Challenge 2019 - official training corpus" -ForegroundColor Cyan
Write-Host "  source      : $BaseUrl"
Write-Host "  destination : $OutDir"
Write-Host "  sets        : $($Sets -join ', ')"
Write-Host "  parallel    : $Parallel"
if ($Limit -gt 0) { Write-Host "  limit       : $Limit file(s) per set (smoke test)" -ForegroundColor Yellow }
if ($Force) { Write-Host "  force       : existing files WILL be overwritten" -ForegroundColor Yellow }
Write-Host ""

function Get-RemoteFileList {
    param([string]$SetName)

    $indexUrl = "$BaseUrl/training_set$SetName/"
    Write-Host "Listing training_set$SetName ..." -NoNewline
    try {
        $response = Invoke-WebRequest -Uri $indexUrl -UseBasicParsing -TimeoutSec 300
    } catch {
        throw "Could not read the directory index for training_set${SetName}: $($_.Exception.Message)"
    }

    $names = [regex]::Matches($response.Content, 'href="(p\d+\.psv)"') |
             ForEach-Object { $_.Groups[1].Value } |
             Sort-Object -Unique
    if ($names.Count -eq 0) {
        throw "No .psv files found in the index for training_set$SetName; the layout may have changed."
    }
    Write-Host " $($names.Count) file(s)"
    return $names
}

$worker = {
    param($Urls, $Paths, $Counter)

    $client = New-Object System.Net.WebClient
    try {
        for ($i = 0; $i -lt $Urls.Count; $i++) {
            $attempt = 0
            while ($true) {
                $attempt++
                try {
                    $client.DownloadFile($Urls[$i], $Paths[$i])
                    if ((Get-Item $Paths[$i]).Length -eq 0) {
                        throw "empty response"
                    }
                    break
                } catch {
                    if (Test-Path $Paths[$i]) { Remove-Item $Paths[$i] -Force -ErrorAction SilentlyContinue }
                    if ($attempt -ge 4) {
                        [void]$Counter.Failures.Add("$($Urls[$i]) :: $($_.Exception.Message)")
                        break
                    }
                    Start-Sleep -Milliseconds (250 * $attempt)
                }
            }
            # A synchronized list is the simplest counter that is safe to share
            # across runspaces; its Count is the number of files handled.
            [void]$Counter.Done.Add(1)
        }
    } finally {
        $client.Dispose()
    }
}

$counter = [hashtable]::Synchronized(@{
    Done     = [System.Collections.ArrayList]::Synchronized((New-Object System.Collections.ArrayList))
    Failures = [System.Collections.ArrayList]::Synchronized((New-Object System.Collections.ArrayList))
})

$totalDownloaded = 0
$totalSkipped = 0

foreach ($set in $Sets) {
    $targetDir = Join-Path $OutDir "training_set$set"
    if (-not (Test-Path $targetDir)) {
        New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
    }

    $names = Get-RemoteFileList -SetName $set
    if ($Limit -gt 0 -and $names.Count -gt $Limit) { $names = $names[0..($Limit - 1)] }

    $urls = New-Object System.Collections.ArrayList
    $paths = New-Object System.Collections.ArrayList
    $skipped = 0
    foreach ($name in $names) {
        $destination = Join-Path $targetDir $name
        if ((-not $Force) -and (Test-Path $destination) -and ((Get-Item $destination).Length -gt 0)) {
            $skipped++
            continue
        }
        [void]$urls.Add("$BaseUrl/training_set$set/$name")
        [void]$paths.Add($destination)
    }

    Write-Host "training_set${set}: $($urls.Count) to download, $skipped already present"
    $totalSkipped += $skipped
    if ($urls.Count -eq 0) { continue }

    $counter.Done.Clear()
    $workers = [Math]::Min($Parallel, $urls.Count)
    $pool = [runspacefactory]::CreateRunspacePool(1, $workers)
    $pool.Open()

    $handles = @()
    $chunkSize = [Math]::Ceiling($urls.Count / $workers)
    for ($start = 0; $start -lt $urls.Count; $start += $chunkSize) {
        $stop = [Math]::Min($start + $chunkSize - 1, $urls.Count - 1)
        $shell = [powershell]::Create()
        $shell.RunspacePool = $pool
        [void]$shell.AddScript($worker)
        [void]$shell.AddArgument($urls[$start..$stop])
        [void]$shell.AddArgument($paths[$start..$stop])
        [void]$shell.AddArgument($counter)
        $handles += [pscustomobject]@{ Shell = $shell; Handle = $shell.BeginInvoke() }
    }

    $expected = $urls.Count
    while ($handles | Where-Object { -not $_.Handle.IsCompleted }) {
        $done = $counter.Done.Count
        Write-Progress -Activity "Downloading training_set$set" `
                       -Status "$done / $expected" `
                       -PercentComplete ([Math]::Min(100, ($done / $expected) * 100))
        Start-Sleep -Milliseconds 500
    }
    foreach ($handle in $handles) {
        [void]$handle.Shell.EndInvoke($handle.Handle)
        $handle.Shell.Dispose()
    }
    $pool.Close()
    $pool.Dispose()
    Write-Progress -Activity "Downloading training_set$set" -Completed

    $present = (Get-ChildItem -Path $targetDir -Filter "*.psv" -File).Count
    Write-Host "training_set${set}: $present .psv file(s) on disk" -ForegroundColor Green
    $totalDownloaded += $counter.Done.Count
}

Write-Host ""
if ($counter.Failures.Count -gt 0) {
    Write-Host "FAILED: $($counter.Failures.Count) file(s) could not be downloaded." -ForegroundColor Red
    $counter.Failures | Select-Object -First 15 | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    Write-Host "Re-run this script to retry only the missing files." -ForegroundColor Yellow
    exit 1
}

Write-Host "Download complete. $totalDownloaded fetched, $totalSkipped already present." -ForegroundColor Green
Write-Host ""
Write-Host "Layout:"
Write-Host "  $OutDir\training_setA\*.psv"
Write-Host "  $OutDir\training_setB\*.psv"
Write-Host ""
Write-Host "data/raw/** is git-ignored except the committed demo files."
Write-Host "Validate the corpus next:"
Write-Host "  python scripts/validate_physionet_dataset.py" -ForegroundColor Cyan
exit 0
