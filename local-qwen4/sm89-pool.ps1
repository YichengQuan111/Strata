# Use the same harness for both libraries, with each build's own pool class layout.
[CmdletBinding()]
param(
    [string]$Base = "$HOME\StrataToolchain\build-sm89-base-3220a5fc48",
    [string]$Opt = "$HOME\StrataToolchain\build-sm89-opt"
)

$ErrorActionPreference = 'Stop'
$engine = (Resolve-Path -LiteralPath "$PSScriptRoot\..\engine").Path
$out = Join-Path $PSScriptRoot "work\perf\pool-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
New-Item -ItemType Directory -Path "$out\old\strata\kernels\cpu" | Out-Null
git -C $engine show 3220a5fc48:engine/include/strata/kernels/cpu/pool.hpp |
    Set-Content -Encoding UTF8 "$out\old\strata\kernels\cpu\pool.hpp"
if ($LASTEXITCODE) { throw 'Missing base header' }
$old = $env:STRATA_Q4_HYBRID_ROWS
Push-Location $out
try {
    foreach ($version in 'A', 'B') {
        $build = if ($version -eq 'A') { $Base } else { $Opt }
        $extra = if ($version -eq 'A') { "/I$out\old" } else { "/I$engine\include" }
        & cl.exe /nologo /std:c++20 /EHsc /arch:AVX2 /O2 /MT /DNDEBUG /DSTRATA_NATIVE_EXPERTS=1 `
            /DSTRATA_OWN_CPU_QUANT=1 /DSTRATA_Q4_OPT=1 /DSTRATA_Q6K_EXPERTS=1 /DSTRATA_VERIFY_MAX_T=8 `
            "/I$build\strata_geometry" $extra "/I$engine\include" "/I$engine\third_party\ggml" `
            "$engine\src\kernels\cpu\bwg_pool_bench.cpp" "/Fe:pool-$version.exe" /link "/LIBPATH:$build" `
            strata_kernels_cpu.lib strata_quant.lib strata_core.lib
        if ($LASTEXITCODE) { throw 'CPU benchmark compilation failed' }
    }
    $hashes = @{}
    foreach ($i in 1..5) {
        $order = if ($i % 2) { 'A', 'B0', 'B1' } else { 'B1', 'B0', 'A' }
        foreach ($gu in 12, 23, 13) {
            $down = if ($gu -eq 13) { 14 } else { 13 }
            foreach ($v in $order) {
                $binary = $v.Substring(0, 1)
                $env:STRATA_Q4_HYBRID_ROWS = if ($v -eq 'B1') { '1' } else { '0' }
                $run = & "$out\pool-$binary.exe" --workers 15 --static --gu $gu --down $down `
                    --arena-mb 384 --warm 125 --calls 2400 --distinct 5 --sum 1 2>&1
                $line = "$i | $gu | $v | " + (($run | Select-String 'ms per layer|^hash|hybrid static|finite') -join ' ')
                $line | Tee-Object -FilePath "$out\measure.log" -Append
                if ($LASTEXITCODE -or $line -notmatch '8192 of 8192 outputs finite.*hash ([a-f0-9]+)') {
                    throw 'Incomplete CPU run or nonfinite output'
                }
                $hash = $Matches[1]
                if ($hashes[$gu] -and $hashes[$gu] -ne $hash) { throw "Output mismatch for GU $gu" }
                $hashes[$gu] = $hash
            }
        }
    }
} finally {
    $env:STRATA_Q4_HYBRID_ROWS = $old
    Pop-Location
}
