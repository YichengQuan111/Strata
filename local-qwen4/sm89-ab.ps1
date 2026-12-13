# Run from an activated Strata toolchain shell. Each input length has a fresh server.
[CmdletBinding()]
param(
    [ValidatePattern('^[ABHLO][0-9]+$')]
    [string[]]$Rounds = @('A01', 'B01', 'A02', 'B02', 'A03', 'B03'),
    [string]$Base = "$HOME\StrataToolchain\build-sm89-base-3220a5fc48\strata.exe",
    [string]$Opt = "$HOME\StrataToolchain\build-sm89-opt\strata.exe",
    [switch]$Sustained
)

$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'work\perf'
if ($Sustained) { $work = Join-Path $work 'sustained' }
$mode = if ($Sustained) { '--sustained' } else { '--tuned' }
$count = if ($Sustained) { 1 } else { 2 }
$tuning = Join-Path $PSScriptRoot 'work\logs\tuning'
$old = @{}
foreach ($name in 'Q4_ENGINE', 'Q4_BENCH_RECORD', 'STRATA_Q4_HYBRID_ROWS', 'STRATA_Q4_LOAN_BACKUP') {
    $old[$name] = [Environment]::GetEnvironmentVariable($name)
}
if (Get-ChildItem Env: | Where-Object Name -Match '^STRATA_.*(TIMING|PROFILE|DUMP|TRACE|DIAG_POOL|IO_STATS|STATE_HASH)') {
    throw 'Use a fresh toolchain shell without diagnostic flags.'
}
try {
    $env:Q4_BENCH_RECORD = '1'
    $results = @()
    foreach ($tag in $Rounds) {
        $variant = $tag.Substring(0, 1)
        $exe = if ($variant -eq 'A') { $Base } else { $Opt }
        $env:Q4_ENGINE = (Resolve-Path -LiteralPath $exe).Path
        # A has neither gate and ignores both variables.
        $env:STRATA_Q4_HYBRID_ROWS = if ($variant -in 'A', 'B', 'H') { '1' } else { '0' }
        $env:STRATA_Q4_LOAN_BACKUP = if ($variant -in 'A', 'B', 'L') { '1' } else { '0' }
        $dest = Join-Path $work $tag
        if ((Get-Process -Name strata -ErrorAction SilentlyContinue) -or
            (Get-NetTCPConnection -State Listen | Where-Object LocalPort -in 8084, 18084)) {
            throw 'Strata or a test port is busy.'
        }
        New-Item -ItemType Directory -Path $dest | Out-Null
        Get-ChildItem Env:STRATA_Q4_HYBRID_ROWS, Env:STRATA_Q4_LOAN_BACKUP, Env:Q4_ENGINE, Env:Q4_BENCH_RECORD |
            Out-File "$dest\env.txt"
        $start = Get-Date
        Write-Output "$tag beginning $($start.ToString('o'))"
        & "$PSScriptRoot\run.cmd" bench.py $mode *> "$dest\tuned.log"
        if ($LASTEXITCODE) { throw "Failed $tag, see $dest\tuned.log" }
        $found = @(Get-ChildItem $tuning -Filter '*_mtp.measure.jsonl' | Where-Object LastWriteTime -ge $start)
        if ($found.Count -ne $count) { throw "Expected $count fresh runs for $tag" }
        foreach ($file in $found) {
            $root = $file.Name.Replace('.measure.jsonl', '')
            Copy-Item -Path "$tuning\$root.*" -Destination $dest
            $meta = Get-Content -LiteralPath $file.FullName -TotalCount 1 | ConvertFrom-Json
            if ($meta.engine -ne $env:Q4_ENGINE -or $meta.sha256 -ne (Get-FileHash $exe).Hash) {
                throw "Unexpected engine for $tag"
            }
            (Select-String -LiteralPath "$dest\$root.log" -Pattern 'hybrid static|saved .*lent|prompt .*generated in').Line
        }
        $results += $dest
        Write-Output "$tag end $(Get-Date -Format o)"
    }
    & "$PSScriptRoot\run.cmd" bench_summary.py @results
    if ($LASTEXITCODE) { throw 'Check the recorded runs.' }
} finally {
    foreach ($name in $old.Keys) {
        [Environment]::SetEnvironmentVariable($name, $old[$name])
    }
}
