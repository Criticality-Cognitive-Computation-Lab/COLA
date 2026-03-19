param(
    [string]$PythonExe = "python",
    [string]$OutputRoot = "d:\ICML_Brain\runs",
    [switch]$NoDownload
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location $repoRoot

New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null

$sharedArgs = @()
if ($NoDownload) {
    $sharedArgs += "--no-download"
}

$runs = @(
    @{
        Name = "SHD_RLIF"
        Args = @(
            "Compare_SNN\task\classification\shd.py",
            "--preset", "official_benchmark",
            "--official-search",
            "--official-search-sources", "lr,surrogate,augm",
            "--model-type", "RLIF",
            "--epochs", "200",
            "--lyapunov-mode", "voltage_only",
            "--seeds", "1,2,3",
            "--output-dir", (Join-Path $OutputRoot "shd_cola_rlif_official")
        )
    },
    @{
        Name = "SHD_RadLIF"
        Args = @(
            "Compare_SNN\task\classification\shd.py",
            "--preset", "official_benchmark",
            "--official-search",
            "--official-search-sources", "lr,surrogate,augm",
            "--model-type", "RadLIF",
            "--epochs", "200",
            "--lyapunov-mode", "voltage_only",
            "--seeds", "1,2,3",
            "--output-dir", (Join-Path $OutputRoot "shd_cola_radlif_official")
        )
    },
    @{
        Name = "NMNIST_RLIF"
        Args = @(
            "Compare_SNN\task\classification\mnist.py",
            "--preset", "official_benchmark",
            "--official-search",
            "--official-search-sources", "lr,surrogate,input_gain",
            "--model-type", "RLIF",
            "--lyapunov-mode", "voltage_only",
            "--seeds", "1,2,3",
            "--output-dir", (Join-Path $OutputRoot "nmnist_cola_rlif_official")
        )
    },
    @{
        Name = "NMNIST_RadLIF"
        Args = @(
            "Compare_SNN\task\classification\mnist.py",
            "--preset", "official_benchmark",
            "--official-search",
            "--official-search-sources", "lr,surrogate,input_gain",
            "--model-type", "RadLIF",
            "--lyapunov-mode", "voltage_only",
            "--seeds", "1,2,3",
            "--output-dir", (Join-Path $OutputRoot "nmnist_cola_radlif_official")
        )
    },
    @{
        Name = "Gesture_RLIF"
        Args = @(
            "Compare_SNN\task\classification\gesture.py",
            "--preset", "official_benchmark",
            "--official-search",
            "--official-search-sources", "lr,surrogate,input_gain,augm",
            "--model-type", "RLIF",
            "--hidden-layers", "128,128",
            "--batch-size", "64",
            "--state-init", "zero",
            "--max-grad-norm", "5.0",
            "--no-lyapunov-expand-grid",
            "--lyapunov-mode", "voltage_only",
            "--seeds", "1,2,3",
            "--output-dir", (Join-Path $OutputRoot "gesture_cola_rlif_official")
        )
    },
    @{
        Name = "Gesture_RadLIF"
        Args = @(
            "Compare_SNN\task\classification\gesture.py",
            "--preset", "official_benchmark",
            "--official-search",
            "--official-search-sources", "lr,surrogate,input_gain,augm",
            "--model-type", "RadLIF",
            "--hidden-layers", "128,128",
            "--batch-size", "64",
            "--state-init", "zero",
            "--max-grad-norm", "5.0",
            "--no-lyapunov-expand-grid",
            "--lyapunov-mode", "voltage_only",
            "--seeds", "1,2,3",
            "--output-dir", (Join-Path $OutputRoot "gesture_cola_radlif_official")
        )
    }
)

foreach ($run in $runs) {
    $args = @($run.Args) + $sharedArgs
    Write-Host ""
    Write-Host (">>> [{0}] {1} {2}" -f $run.Name, $PythonExe, ($args -join " "))
    & $PythonExe @args
    if ($LASTEXITCODE -ne 0) {
        throw ("Run failed: {0}" -f $run.Name)
    }
}

Write-Host ""
Write-Host "All six table-comparable SNN runs completed."
