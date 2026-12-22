param(
    [string]$OnnxRuntimeRoot = (Join-Path $PSScriptRoot 'vendor\onnxruntime-win-x64-1.32.0'),
    [string]$BuildDir = (Join-Path $PSScriptRoot 'build')
)
$ErrorActionPreference = 'Stop'
$cmake = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$compiler = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC\14.50.35717\bin\Hostx64\x64\cl.exe'
if (-not (Test-Path -LiteralPath $cmake)) { throw "CMake was not found at expected installed Build Tools path: $cmake" }
if (-not (Test-Path -LiteralPath (Join-Path $OnnxRuntimeRoot 'include\onnxruntime_cxx_api.h'))) {
    throw "Missing official ONNX Runtime C++ SDK headers under $OnnxRuntimeRoot"
}
& $cmake -S $PSScriptRoot -B $BuildDir -G 'Visual Studio 18 2026' -A x64 "-DONNXRUNTIME_ROOT=$OnnxRuntimeRoot"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed with exit code $LASTEXITCODE" }
& $cmake --build $BuildDir --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "C++ build failed with exit code $LASTEXITCODE" }
$versionText = & $compiler /Bv 2>&1 | Out-String
$resultsDir = Join-Path $PSScriptRoot 'results'
New-Item -ItemType Directory -Force -Path $resultsDir | Out-Null
$versionText | Set-Content -Encoding utf8 (Join-Path $PSScriptRoot 'results\compiler_info.txt')
Write-Host "Built $BuildDir\Release\fi2010_onnx_benchmark.exe"
