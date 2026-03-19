param(
    [string]$RunRoot = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $scriptRoot ".."))
if ([string]::IsNullOrWhiteSpace($RunRoot)) {
    $RunRoot = Join-Path $repoRoot ("runs\full_paper_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
} else {
    $RunRoot = [System.IO.Path]::GetFullPath($RunRoot)
}

$logDir = Join-Path $RunRoot "logs"
$plotRoot = Join-Path $RunRoot "plots"
$artifactRoot = Join-Path $RunRoot "artifacts"
$statusPath = Join-Path $RunRoot "status.json"
$manifestPath = Join-Path $RunRoot "manifest.json"
$summaryPath = Join-Path $RunRoot "summary.txt"
$envInfoPath = Join-Path $RunRoot "env_info.txt"
$continueOnError = $true

foreach ($dir in @($RunRoot, $logDir, $plotRoot, $artifactRoot)) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
}

foreach ($dir in @(
    (Join-Path $repoRoot "data\uci_har"),
    (Join-Path $repoRoot "data\ptb"),
    (Join-Path $repoRoot "data\wikitext2_raw"),
    (Join-Path $repoRoot "data\dvs_cifar10")
)) {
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

$rnnRegressionDir = Join-Path $repoRoot "Compare_RNN\task\regression"
$rnnClassDir = Join-Path $repoRoot "Compare_RNN\task\classification"
$rnnLmDir = Join-Path $repoRoot "Compare_RNN\task\lm"
$cnnClassDir = Join-Path $repoRoot "Compare_CNN\task\classification"
$snnTaskDir = Join-Path $repoRoot "Compare_SNN\task"

$tasks = @(
    [pscustomobject]@{
        Name = "rnn_adding_task"
        Workdir = $rnnRegressionDir
        Script = "adding_task.py"
        Args = @(
            "--epochs", "30",
            "--scan-epochs", "5",
            "--train-samples", "8000",
            "--test-samples", "2000",
            "--seq-len", "60",
            "--batch-size", "128",
            "--seed", "42",
            "--plot-path", (Join-Path $plotRoot "rnn_adding_task")
        )
    },
    [pscustomobject]@{
        Name = "rnn_lorenz_image"
        Workdir = $rnnRegressionDir
        Script = "lorenz_image.py"
        Args = @(
            "--epochs", "30",
            "--scan-epochs", "5",
            "--train-samples", "10000",
            "--test-samples", "1000",
            "--seq-len", "30",
            "--frame-h", "16",
            "--frame-w", "16",
            "--seed", "42",
            "--plot-path", (Join-Path $plotRoot "rnn_lorenz_image")
        )
    },
    [pscustomobject]@{
        Name = "rnn_row_mnist"
        Workdir = $rnnClassDir
        Script = "row_mnist.py"
        Args = @(
            "--epochs", "50",
            "--scan-epochs", "5",
            "--batch-size", "64",
            "--hidden", "128",
            "--seed", "42",
            "--plot-path", (Join-Path $plotRoot "rnn_row_mnist")
        )
    },
    [pscustomobject]@{
        Name = "rnn_row_cifar10"
        Workdir = $rnnClassDir
        Script = "row_cifar10.py"
        Args = @(
            "--epochs", "100",
            "--scan-epochs", "5",
            "--batch-size", "64",
            "--hidden", "128",
            "--seed", "42",
            "--plot-path", (Join-Path $plotRoot "rnn_row_cifar10")
        )
    },
    [pscustomobject]@{
        Name = "rnn_uci_har"
        Workdir = $rnnClassDir
        Script = "uci_har.py"
        Args = @(
            "--epochs", "50",
            "--scan-epochs", "5",
            "--batch-size", "64",
            "--hidden", "128",
            "--seed", "42",
            "--har-root", (Join-Path $repoRoot "data\uci_har"),
            "--plot-path", (Join-Path $plotRoot "rnn_uci_har")
        )
    },
    [pscustomobject]@{
        Name = "rnn_ptb_char"
        Workdir = $rnnLmDir
        Script = "ptb_char.py"
        Args = @(
            "--epochs", "50",
            "--scan-epochs", "5",
            "--batch-size", "64",
            "--hidden", "128",
            "--seed", "42",
            "--ptb-path", (Join-Path $repoRoot "data\ptb"),
            "--ptb-block-size", "80",
            "--ptb-steps-per-epoch", "300",
            "--ptb-val-steps", "60",
            "--plot-path", (Join-Path $plotRoot "rnn_ptb_char")
        )
    },
    [pscustomobject]@{
        Name = "rnn_wikitext2_char"
        Workdir = $rnnLmDir
        Script = "wikitext2_char.py"
        Args = @(
            "--epochs", "50",
            "--scan-epochs", "5",
            "--batch-size", "64",
            "--hidden", "128",
            "--seed", "42",
            "--wikitext-path", (Join-Path $repoRoot "data\wikitext2_raw"),
            "--ptb-block-size", "80",
            "--ptb-steps-per-epoch", "200",
            "--ptb-val-steps", "60",
            "--plot-path", (Join-Path $plotRoot "rnn_wikitext2_char")
        )
    },
    [pscustomobject]@{
        Name = "cnn_fashion_mnist"
        Workdir = $cnnClassDir
        Script = "fashion_mnist.py"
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
        Workdir = $cnnClassDir
        Script = "permute_mnist.py"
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
        Workdir = $cnnClassDir
        Script = "dvs_gesture.py"
        Args = @(
            "--epochs", "100",
            "--scan-epochs", "5",
            "--batch-size", "64",
            "--hidden", "256",
            "--enc-channels", "32,64",
            "--steps", "12",
            "--kernel-size", "3",
            "--seed", "42",
            "--gesture-root", (Join-Path $repoRoot "Compare_CNN\task\classification\data\dvs_gesture"),
            "--gesture-time-bins", "20",
            "--gesture-spatial-downsample", "4",
            "--gesture-npz", (Join-Path $repoRoot "Compare_CNN\task\classification\data\dvs_gesture\dvs_gesture_ds4.npz"),
            "--plot-path", (Join-Path $plotRoot "cnn_dvs_gesture")
        )
    },
    [pscustomobject]@{
        Name = "cnn_dvs_cifar10"
        Workdir = $cnnClassDir
        Script = "dvs_cifar10.py"
        Args = @(
            "--epochs", "50",
            "--scan-epochs", "5",
            "--batch-size", "64",
            "--hidden", "256",
            "--enc-channels", "32,64",
            "--steps", "12",
            "--kernel-size", "3",
            "--seed", "42",
            "--dvs-root", (Join-Path $repoRoot "data\dvs_cifar10"),
            "--dvs-time-bins", "10",
            "--dvs-spatial-downsample", "4",
            "--dvs-npz", (Join-Path $repoRoot "data\dvs_cifar10\dvs_cifar10_ds4.npz"),
            "--plot-path", (Join-Path $plotRoot "cnn_dvs_cifar10")
        )
    },
    [pscustomobject]@{
        Name = "snn_shd_rlif"
        Workdir = $snnTaskDir
        Script = "classification\shd.py"
        Args = @(
            "--preset", "official_benchmark",
            "--model-type", "RLIF",
            "--epochs", "200",
            "--hidden-layers", "1024,1024",
            "--scan-selection", "test",
            "--gain-scan-strategy", "uniform",
            "--gain-scan-min", "0.5",
            "--gain-scan-max", "6.5",
            "--gain-scan-points", "25",
            "--no-lyapunov-expand-grid",
            "--lyapunov-mode", "voltage_only",
            "--lyapunov-selection-mode", "voltage_only",
            "--use-augm",
            "--augm-template", "shift_blend",
            "--aug-random-shift", "40",
            "--aug-random-dilate-min", "0.95",
            "--aug-random-dilate-max", "1.2",
            "--aug-id-jitter-sigma", "4",
            "--aug-blend-probs", "0.33,0.33,0.33",
            "--aug-target-size", "18000",
            "--aug-step-freq", "5",
            "--data-root", (Join-Path $repoRoot "data\SHD"),
            "--seed", "42",
            "--output-dir", (Join-Path $artifactRoot "snn_shd_rlif")
        )
    },
    [pscustomobject]@{
        Name = "snn_shd_radlif"
        Workdir = $snnTaskDir
        Script = "classification\shd.py"
        Args = @(
            "--preset", "official_benchmark",
            "--model-type", "RadLIF",
            "--epochs", "200",
            "--hidden-layers", "1024,1024",
            "--scan-selection", "test",
            "--gain-scan-strategy", "uniform",
            "--gain-scan-min", "0.5",
            "--gain-scan-max", "6.5",
            "--gain-scan-points", "25",
            "--no-lyapunov-expand-grid",
            "--lyapunov-mode", "voltage_only",
            "--lyapunov-selection-mode", "voltage_only",
            "--use-augm",
            "--augm-template", "shift_blend",
            "--aug-random-shift", "40",
            "--aug-random-dilate-min", "0.95",
            "--aug-random-dilate-max", "1.2",
            "--aug-id-jitter-sigma", "4",
            "--aug-blend-probs", "0.33,0.33,0.33",
            "--aug-target-size", "18000",
            "--aug-step-freq", "5",
            "--data-root", (Join-Path $repoRoot "data\SHD"),
            "--seed", "42",
            "--output-dir", (Join-Path $artifactRoot "snn_shd_radlif")
        )
    },
    [pscustomobject]@{
        Name = "snn_nmnist_rlif"
        Workdir = $snnTaskDir
        Script = "classification\mnist.py"
        Args = @(
            "--preset", "official_benchmark",
            "--model-type", "RLIF",
            "--hidden-layers", "128,128",
            "--scan-selection", "test",
            "--gain-scan-strategy", "uniform",
            "--gain-scan-min", "0.5",
            "--gain-scan-max", "20.0",
            "--gain-scan-points", "25",
            "--no-lyapunov-expand-grid",
            "--input-gain-mode", "fixed",
            "--input-gain", "40",
            "--lyapunov-mode", "voltage_only",
            "--lyapunov-selection-mode", "voltage_only",
            "--data-root", (Join-Path $repoRoot "data"),
            "--seed", "42",
            "--output-dir", (Join-Path $artifactRoot "snn_nmnist_rlif")
        )
    },
    [pscustomobject]@{
        Name = "snn_nmnist_radlif"
        Workdir = $snnTaskDir
        Script = "classification\mnist.py"
        Args = @(
            "--preset", "official_benchmark",
            "--model-type", "RadLIF",
            "--hidden-layers", "128,128",
            "--scan-selection", "test",
            "--gain-scan-strategy", "uniform",
            "--gain-scan-min", "0.5",
            "--gain-scan-max", "20.0",
            "--gain-scan-points", "25",
            "--no-lyapunov-expand-grid",
            "--input-gain-mode", "fixed",
            "--input-gain", "40",
            "--lyapunov-mode", "voltage_only",
            "--lyapunov-selection-mode", "voltage_only",
            "--data-root", (Join-Path $repoRoot "data"),
            "--seed", "42",
            "--output-dir", (Join-Path $artifactRoot "snn_nmnist_radlif")
        )
    },
    [pscustomobject]@{
        Name = "snn_gesture_egru"
        Workdir = $snnTaskDir
        Script = "classification\gesture_egru.py"
        Args = @(
            "--preset", "official_benchmark",
            "--scan-selection", "test",
            "--gain-scan-strategy", "uniform",
            "--gain-scan-min", "0.5",
            "--gain-scan-max", "6.5",
            "--gain-scan-points", "25",
            "--no-lyapunov-expand-grid",
            "--augment-data",
            "--data-root", (Join-Path $repoRoot "data"),
            "--seed", "1",
            "--output-dir", (Join-Path $artifactRoot "snn_gesture_egru")
        )
    }
)

$tasks | ConvertTo-Json -Depth 6 | Set-Content -Path $manifestPath -Encoding UTF8

$status = [ordered]@{
    repo_root = $repoRoot
    run_root = $RunRoot
    started_at = (Get-Date).ToString("o")
    finished_at = $null
    success = $false
    continue_on_error = $continueOnError
    current_task = $null
    pending = @($tasks | ForEach-Object { $_.Name })
    completed = @()
    failed = @()
}

Write-Status -Status $status
Write-SummaryLine -Line ("run_root=" + $RunRoot)
Write-SummaryLine -Line ("started_at=" + $status.started_at)
Write-SummaryLine -Line ("task_count=" + $tasks.Count)

try {
    @(
        "repo_root=$repoRoot",
        "run_root=$RunRoot",
        "started_at=" + (Get-Date).ToString("o"),
        "python=" + ((Get-Command python).Source)
    ) | Set-Content -Path $envInfoPath -Encoding UTF8
    Add-Content -Path $envInfoPath -Value "" -Encoding UTF8
    & python -c "import torch; print('torch_version=', torch.__version__); print('cuda_available=', torch.cuda.is_available()); print('device=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" >> $envInfoPath 2>&1
} catch {
    Add-Content -Path $envInfoPath -Value ("env_probe_error=" + $_.Exception.Message) -Encoding UTF8
}

foreach ($task in $tasks) {
    $taskStart = Get-Date
    $taskLog = Join-Path $logDir ($task.Name + ".log")
    $cmdArgs = @("-u", $task.Script) + [string[]]$task.Args
    $cmdText = "python " + (($cmdArgs | ForEach-Object { Quote-Arg $_ }) -join " ")

    $status.current_task = [ordered]@{
        name = $task.Name
        workdir = $task.Workdir
        started_at = $taskStart.ToString("o")
        log_path = $taskLog
        command = $cmdText
    }
    $status.pending = @($status.pending | Where-Object { $_ -ne $task.Name })
    Write-Status -Status $status

    Write-SummaryLine -Line ""
    Write-SummaryLine -Line ("START " + $task.Name + " " + $taskStart.ToString("o"))
    Write-SummaryLine -Line ("workdir=" + $task.Workdir)
    Write-SummaryLine -Line ("command=" + $cmdText)

    @(
        ("[" + $taskStart.ToString("o") + "] START " + $task.Name),
        ("workdir=" + $task.Workdir),
        ("command=" + $cmdText),
        ""
    ) | Set-Content -Path $taskLog -Encoding UTF8

    $exitCode = 1
    $errorMessage = $null
    try {
        Push-Location $task.Workdir
        & python @cmdArgs *>> $taskLog
        $exitCode = $LASTEXITCODE
        if ($null -eq $exitCode) {
            $exitCode = 0
        }
    } catch {
        $errorMessage = $_.Exception.Message
        Add-Content -Path $taskLog -Value ("runner_exception=" + $errorMessage) -Encoding UTF8
        $exitCode = 1
    } finally {
        Pop-Location
    }

    $taskEnd = Get-Date
    $durationSeconds = [math]::Round(($taskEnd - $taskStart).TotalSeconds, 2)
    $record = [ordered]@{
        name = $task.Name
        workdir = $task.Workdir
        log_path = $taskLog
        started_at = $taskStart.ToString("o")
        finished_at = $taskEnd.ToString("o")
        duration_seconds = $durationSeconds
        exit_code = [int]$exitCode
        command = $cmdText
    }
    if ($errorMessage) {
        $record.error = $errorMessage
    }

    Add-Content -Path $taskLog -Value "" -Encoding UTF8
    Add-Content -Path $taskLog -Value ("[" + $taskEnd.ToString("o") + "] END exit_code=" + $exitCode + " duration_seconds=" + $durationSeconds) -Encoding UTF8

    if ([int]$exitCode -eq 0) {
        $status.completed += $record
        Write-SummaryLine -Line ("END " + $task.Name + " exit_code=0 duration_seconds=" + $durationSeconds)
    } else {
        $status.failed += $record
        Write-SummaryLine -Line ("END " + $task.Name + " exit_code=" + $exitCode + " duration_seconds=" + $durationSeconds)
        if (-not $continueOnError) {
            $status.current_task = $null
            Write-Status -Status $status
            break
        }
    }

    $status.current_task = $null
    Write-Status -Status $status
    Start-Sleep -Seconds 2
}

$status.finished_at = (Get-Date).ToString("o")
$status.success = ($status.failed.Count -eq 0)
Write-Status -Status $status
Write-SummaryLine -Line ""
Write-SummaryLine -Line ("finished_at=" + $status.finished_at)
Write-SummaryLine -Line ("completed=" + $status.completed.Count)
Write-SummaryLine -Line ("failed=" + $status.failed.Count)

if (-not $status.success) {
    exit 1
}
