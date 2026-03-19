param(
    [string]$RunRoot = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $scriptRoot ".."))
if ([string]::IsNullOrWhiteSpace($RunRoot)) {
    $RunRoot = Join-Path $repoRoot ("runs\cnn_maintex_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
} else {
    $RunRoot = [System.IO.Path]::GetFullPath($RunRoot)
}

$logDir = Join-Path $RunRoot "logs"
$plotRoot = Join-Path $RunRoot "plots"
$statusPath = Join-Path $RunRoot "status.json"
$manifestPath = Join-Path $RunRoot "manifest.json"
$summaryPath = Join-Path $RunRoot "summary.txt"
$continueOnError = $true

foreach ($dir in @($RunRoot, $logDir, $plotRoot)) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
}

$env:PYTHONUNBUFFERED = "1"

function Quote-Arg {
    param([string]$Value)
    if ($null -eq $Value) {
        return '""'
    }
    if ($Value -match '[\s"]') {
        return '"' + ($Value -replace '"', '\"') + '"'
    }
    return $Value
}

function Write-Status {
    param([hashtable]$Status)
    $Status | ConvertTo-Json -Depth 8 | Set-Content -Path $statusPath -Encoding UTF8
}

function Write-SummaryLine {
    param([string]$Line)
    Add-Content -Path $summaryPath -Value $Line -Encoding UTF8
}

$tasks = @(
    [pscustomobject]@{
        Name = "cnn_fashion_mnist"
        Workdir = $repoRoot
        Script = "Compare_CNN\task\classification\fashion_mnist.py"
        Args = @(
            "--epochs", "50",
            "--scan-epochs", "5",
            "--batch-size", "64",
            "--hidden", "128",
            "--enc-channels", "16,32",
            "--steps", "12",
            "--kernel-size", "3",
            "--seed", "42",
            "--plot-path", (Join-Path $plotRoot "cnn_fashion_mnist")
        )
    },
    [pscustomobject]@{
        Name = "cnn_permute_mnist"
        Workdir = $repoRoot
        Script = "Compare_CNN\task\classification\permute_mnist.py"
        Args = @(
            "--epochs", "50",
            "--scan-epochs", "5",
            "--batch-size", "64",
            "--hidden", "128",
            "--enc-channels", "16,32",
            "--steps", "12",
            "--kernel-size", "3",
            "--seed", "42",
            "--permute-seed", "1234",
            "--plot-path", (Join-Path $plotRoot "cnn_permute_mnist")
        )
    },
    [pscustomobject]@{
        Name = "cnn_dvs_gesture"
        Workdir = $repoRoot
        Script = "Compare_CNN\task\classification\dvs_gesture.py"
        Args = @(
            "--epochs", "100",
            "--scan-epochs", "5",
            "--batch-size", "64",
            "--hidden", "256",
            "--enc-channels", "32,64",
            "--steps", "12",
            "--kernel-size", "3",
            "--seed", "42",
            "--gesture-root", "data/dvs_gesture",
            "--gesture-time-bins", "20",
            "--gesture-spatial-downsample", "4",
            "--gesture-npz", "data/dvs_gesture/dvs_gesture_ds4.npz",
            "--plot-path", (Join-Path $plotRoot "cnn_dvs_gesture")
        )
    },
    [pscustomobject]@{
        Name = "cnn_dvs_cifar10"
        Workdir = $repoRoot
        Script = "Compare_CNN\task\classification\dvs_cifar10.py"
        Args = @(
            "--epochs", "50",
            "--scan-epochs", "5",
            "--batch-size", "64",
            "--hidden", "256",
            "--enc-channels", "32,64",
            "--steps", "12",
            "--kernel-size", "3",
            "--seed", "42",
            "--dvs-root", "data/dvs_cifar10",
            "--dvs-time-bins", "10",
            "--dvs-spatial-downsample", "4",
            "--dvs-npz", "data/dvs_cifar10/dvs_cifar10_ds4.npz",
            "--plot-path", (Join-Path $plotRoot "cnn_dvs_cifar10")
        )
    }
)

$manifest = @()
foreach ($task in $tasks) {
    $manifest += [ordered]@{
        Name = $task.Name
        Workdir = $task.Workdir
        Script = $task.Script
        Args = @($task.Args)
    }
}
$manifest | ConvertTo-Json -Depth 6 | Set-Content -Path $manifestPath -Encoding UTF8

$status = [ordered]@{
    started_at = (Get-Date).ToString("o")
    current_task = $null
    success = $false
    continue_on_error = $continueOnError
    run_root = $RunRoot
    failed = @()
    repo_root = $repoRoot
    finished_at = $null
    completed = @()
    pending = @($tasks.Name)
}
Write-Status -Status $status

Set-Content -Path $summaryPath -Value @(
    "run_root=$RunRoot"
    "started_at=$($status.started_at)"
    "task_count=$($tasks.Count)"
    ""
) -Encoding UTF8

foreach ($task in $tasks) {
    $logPath = Join-Path $logDir ($task.Name + ".log")
    $argsQuoted = @($task.Args | ForEach-Object { Quote-Arg ([string]$_) })
    $cmdText = "python -u " + (Quote-Arg $task.Script) + " " + ($argsQuoted -join " ")

    $current = [ordered]@{
        name = $task.Name
        workdir = $task.Workdir
        started_at = (Get-Date).ToString("o")
        log_path = $logPath
        command = $cmdText
    }

    $status.current_task = $current
    $status.pending = @($status.pending | Where-Object { $_ -ne $task.Name })
    Write-Status -Status $status

    Write-SummaryLine -Line ("START {0} {1}" -f $task.Name, $current.started_at)
    Write-SummaryLine -Line ("workdir={0}" -f $task.Workdir)
    Write-SummaryLine -Line ("command={0}" -f $cmdText)

    Push-Location $task.Workdir
    try {
        $started = Get-Date
        & python -u $task.Script @($task.Args) *>&1 | Tee-Object -FilePath $logPath
        $exitCode = $LASTEXITCODE
        $finished = Get-Date
        $duration = [Math]::Round(($finished - $started).TotalSeconds, 2)
    } finally {
        Pop-Location
    }

    if ($null -eq $exitCode) {
        $exitCode = 0
    }

    if ($exitCode -eq 0) {
        $status.completed += [ordered]@{
            name = $task.Name
            workdir = $task.Workdir
            log_path = $logPath
            started_at = $current.started_at
            finished_at = $finished.ToString("o")
            duration_seconds = $duration
            exit_code = $exitCode
            command = $cmdText
        }
        Write-SummaryLine -Line ("END {0} exit_code={1} duration_seconds={2}" -f $task.Name, $exitCode, $duration)
        Write-SummaryLine -Line ""
    } else {
        $status.failed += [ordered]@{
            name = $task.Name
            workdir = $task.Workdir
            log_path = $logPath
            started_at = $current.started_at
            finished_at = $finished.ToString("o")
            duration_seconds = $duration
            exit_code = $exitCode
            command = $cmdText
        }
        Write-SummaryLine -Line ("FAIL {0} exit_code={1} duration_seconds={2}" -f $task.Name, $exitCode, $duration)
        Write-SummaryLine -Line ""
        if (-not $continueOnError) {
            break
        }
    }

    $status.current_task = $null
    Write-Status -Status $status
}

$status.finished_at = (Get-Date).ToString("o")
$status.success = ($status.failed.Count -eq 0)
Write-Status -Status $status
