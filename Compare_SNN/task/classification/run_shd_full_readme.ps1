$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$env:PYTHONUNBUFFERED = "1"

Set-Location "d:\ICML_Brain\Compare_SNN\task"

python classification\shd.py `
  --preset official_benchmark `
  --official-search `
  --official-search-sources lr,surrogate,augm `
  --model-type RLIF `
  --epochs 200 `
  --lyapunov-mode voltage_only `
  --lyapunov-selection-mode voltage_only `
  --seeds 1,2,3 `
  --output-dir d:\ICML_Brain\runs\table_cmp\shd_rlif

python classification\shd.py `
  --preset official_benchmark `
  --official-search `
  --official-search-sources lr,surrogate,augm `
  --model-type RadLIF `
  --epochs 200 `
  --lyapunov-mode voltage_only `
  --lyapunov-selection-mode voltage_only `
  --seeds 1,2,3 `
  --output-dir d:\ICML_Brain\runs\table_cmp\shd_radlif
