param(
    [string]$BuildExe = (Join-Path $PSScriptRoot 'build\Release\fi2010_onnx_benchmark.exe'),
    [int]$Warmup = 1000,
    [int]$Iterations = 10000,
    [int]$Repetitions = 5,
    [int]$Threads = 1
)
$ErrorActionPreference = 'Stop'
$deployment = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$models = @(
    'teacher_a_seed123_epoch8',
    'student_s3_distilled',
    'student_s0_supervised'
)
$rawDir = Join-Path $PSScriptRoot 'results\cpu_raw'
New-Item -ItemType Directory -Force -Path $rawDir | Out-Null
for ($rep = 1; $rep -le $Repetitions; $rep++) {
    # Rotate model order between independent fresh-process repetitions to reduce
    # systematic order/thermal bias while retaining identical settings.
    $offset = ($rep - 1) % $models.Count
    $order = @()
    for ($j = 0; $j -lt $models.Count; $j++) {
        $order += $models[($offset + $j) % $models.Count]
    }
    foreach ($modelId in $order) {
        $model = Join-Path $deployment "models\$modelId.onnx"
        $reference = Join-Path $PSScriptRoot "results\python_reference\${modelId}_logits.csv"
        if (-not (Test-Path -LiteralPath $reference)) {
            throw "Missing Python ONNX Runtime reference: $reference"
        }
        $raw = Join-Path $rawDir "${modelId}_rep$rep.csv"
        $summary = Join-Path $rawDir "${modelId}_rep$rep.summary.txt"
        & $BuildExe --model-id $modelId --model $model --input (Join-Path $deployment 'benchmark_inputs\validation_window_batch1.csv') `
            --expected-logits $reference --raw-csv $raw --threads $Threads --warmup $Warmup --iterations $Iterations --repetitions 1 `
            *> $summary
        if ($LASTEXITCODE -ne 0) { throw "Benchmark failed for $modelId repetition $rep; see $summary" }
        Write-Host "Completed $modelId repetition $rep/$Repetitions"
    }
}
