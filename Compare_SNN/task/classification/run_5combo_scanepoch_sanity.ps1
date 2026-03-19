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
        Name = "SHD_RLIF_Sanity"
        Args = @(
            "Compare_SNN\task\classification\shd.py",
            "--preset", "official_benchmark",
            "--model-type", "RLIF",
            "--epochs", "1",
            "--scan-epochs", "1",
            "--batch-size", "32",
            "--train-limit", "256",
            "--test-limit", "128",
            "--gains", "0.9,1.0",
            "--no-lyapunov-expand-grid",
            "--output-dir", (Join-Path $OutputRoot "shd_rlif_scanepoch_sanity")
        )
    },
    @{
        Name = "SHD_RadLIF_Sanity"
        Args = @(
            "Compare_SNN\task\classification\shd.py",
            "--preset", "official_benchmark",
            "--no-official-search",
            "--model-type", "RadLIF",
            "--epochs", "1",
            "--scan-epochs", "1",
            "--batch-size", "32",
            "--train-limit", "256",
            "--test-limit", "128",
            "--gains", "0.9,1.0",
            "--lyapunov-mode", "voltage_only",
            "--no-lyapunov-expand-grid",
            "--output-dir", (Join-Path $OutputRoot "shd_radlif_scanepoch_sanity")
        )
    },
    @{
        Name = "NMNIST_RLIF_Sanity"
        Args = @(
            "Compare_SNN\task\classification\mnist.py",
            "--preset", "quick",
            "--model-type", "RLIF",
            "--epochs", "3",
            "--scan-epochs", "1",
            "--train-limit", "1024",
            "--test-limit", "256",
            "--gains", "0.9,1.0,1.1",
            "--output-dir", (Join-Path $OutputRoot "nmnist_rlif_scanepoch_sanity")
        )
    },
    @{
        Name = "NMNIST_RadLIF_Sanity"
        Args = @(
            "Compare_SNN\task\classification\mnist.py",
            "--preset", "quick",
            "--model-type", "RadLIF",
            "--epochs", "3",
            "--scan-epochs", "1",
            "--train-limit", "1024",
            "--test-limit", "256",
            "--gains", "0.9,1.0,1.1",
            "--lyapunov-mode", "voltage_only",
            "--output-dir", (Join-Path $OutputRoot "nmnist_radlif_scanepoch_sanity")
        )
    },
    @{
        Name = "Gesture_RLIF_Sanity"
        Args = @(
            "Compare_SNN\task\classification\gesture.py",
            "--preset", "official_benchmark",
            "--model-type", "RLIF",
            "--epochs", "1",
            "--scan-epochs", "1",
            "--batch-size", "8",
            "--train-limit", "256",
            "--test-limit", "64",
            "--gains", "0.9,1.0",
            "--no-lyapunov-expand-grid",
            "--output-dir", (Join-Path $OutputRoot "gesture_rlif_scanepoch_sanity")
        )
    },
    @{
        Name = "Gesture_RadLIF_Sanity"
        Args = @(
            "Compare_SNN\task\classification\gesture.py",
            "--preset", "official_benchmark",
            "--model-type", "RadLIF",
            "--epochs", "1",
            "--scan-epochs", "1",
            "--batch-size", "4",
            "--train-limit", "128",
            "--test-limit", "64",
            "--gains", "0.9,1.0",
            "--lyapunov-mode", "voltage_only",
            "--no-lyapunov-expand-grid",
            "--output-dir", (Join-Path $OutputRoot "gesture_radlif_scanepoch_sanity")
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
Write-Host "All six sanity runs completed."
