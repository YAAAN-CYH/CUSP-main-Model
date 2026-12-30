param(
    [string]$Python = 'python',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [string]$Cgmacros = $env:CUSP_CGMACROS_DIR,
    [switch]$BuildReferences,
    [switch]$VerifyOnly
)
$ErrorActionPreference = 'Stop'
if ($VerifyOnly -and $BuildReferences) { throw 'Choose either -VerifyOnly or -BuildReferences.' }
if ($Cgmacros -and (-not $VerifyOnly)) {
    $Cgmacros = (Resolve-Path -LiteralPath $Cgmacros).Path
}
Push-Location (Join-Path $PSScriptRoot '../..')
$environment = @{}
try {
    foreach ($key in 'PYTHONUTF8','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','PYTHONPATH','CUSP_CGMACROS_DIR') {
        $environment[$key] = [Environment]::GetEnvironmentVariable($key)
    }
    $env:PYTHONUTF8 = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '2'
    if ($Cgmacros) { $env:CUSP_CGMACROS_DIR = $Cgmacros }
    if (Test-Path '.cusp_env/Lib/site-packages') {
        $env:PYTHONPATH = (Resolve-Path '.cusp_env/Lib/site-packages').Path
    }
    function Invoke-CuspDeepStep {
        & $Python -B -u @args
        if ($LASTEXITCODE -ne 0) { throw "Experiment failed ($LASTEXITCODE) $args" }
    }
    Invoke-CuspDeepStep -m unittest discover -s tests -v
    if ($BuildReferences) {
        Invoke-CuspDeepStep run_cgmacros_multimodal.py --seed 321 --sensor-mode single --ensemble-profile optimized --save-predictions --device $Device --out output/embc_v2/cg_full/single_gap0
        Invoke-CuspDeepStep embc2027/run_sensor_benchmark.py --seed 321 --out output/embc_v2/cg60 --retrain
        Invoke-CuspDeepStep embc2027/run_sensor_benchmark.py --seed 42 --out output/embc_v2/cg60_dev42 --retrain
    }
    if (-not $VerifyOnly) {
        foreach ($ref in 'cg_full/single_gap0/test_predictions.csv','cg60/dense.parquet','cg60/augmented.parquet','cg60_dev42/dense.parquet','cg60_dev42/augmented.parquet') {
            if (-not (Test-Path -LiteralPath "output/embc_v2/$ref")) {
                throw "Missing $ref. Run with -BuildReferences -Cgmacros <ZIP path> first."
            }
        }
        Invoke-CuspDeepStep embc2027/deep/prepare.py
        Invoke-CuspDeepStep embc2027/deep/train.py --device $Device
    }
    Invoke-CuspDeepStep embc2027/deep/score.py
    Invoke-CuspDeepStep embc2027/deep/check_replay.py
    Invoke-CuspDeepStep embc2027/deep/report.py
} finally {
    foreach ($key in $environment.Keys) {
        [Environment]::SetEnvironmentVariable($key, $environment[$key])
    }
    Pop-Location
}
