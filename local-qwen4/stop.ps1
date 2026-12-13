[CmdletBinding(SupportsShouldProcess)]
param()

$ErrorActionPreference = 'Stop'
$root = if ($env:Q4_HOME) { $env:Q4_HOME } else { Join-Path $PSScriptRoot '..\..\Qwen4_35B_A3B' }
$pythonPath = Join-Path (Resolve-Path -LiteralPath $root).Path 'runtime\control\python\python.exe'
$launcherPath = [regex]::Escape((Join-Path $PSScriptRoot 'launch.py'))
$launcherArgument = '(?:^|\s)"?' + $launcherPath + '"?(?=\s|$)'

$servers = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object {
    $_.ExecutablePath -eq $pythonPath -and $_.CommandLine -and
        $_.CommandLine.Replace('/', '\') -match $launcherArgument -and
        $_.CommandLine -notmatch '(?:^|\s)"?--prepare"?(?=\s|$)'
})

if ($servers.Count -eq 0) {
    Write-Output 'Strata UD-Q4_K_M is already stopped.'
    return
}

foreach ($server in $servers) {
    $process = Get-Process -Id $server.ProcessId -ErrorAction SilentlyContinue
    if (!$process -or $process.HasExited) { continue }
    if ($process.Path -ne $pythonPath) {
        throw "Process $($server.ProcessId) changed before shutdown."
    }
    if (!$PSCmdlet.ShouldProcess("Strata UD-Q4_K_M server PID $($process.Id)", 'Stop the server and release its inference engine')) {
        continue
    }

    $children = @(Get-CimInstance Win32_Process -Filter "ParentProcessId = $($process.Id) AND (Name = 'strata.exe' OR Name = 'strata-vision.exe')" |
        ForEach-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue })

    # Strata's Windows job object closes its inference and vision child processes when the server exits.
    try {
        $process.Kill()
    } catch {
        if (!$process.HasExited) { throw }
    }
    if (!$process.WaitForExit(10000)) {
        throw "Strata UD-Q4_K_M server PID $($server.ProcessId) did not exit within 10 seconds."
    }
    foreach ($child in $children) {
        if (!$child.WaitForExit(10000)) {
            throw "Strata child process PID $($child.Id) did not exit within 10 seconds."
        }
    }
    Write-Output "Strata UD-Q4_K_M stopped (server PID $($server.ProcessId))."
}
