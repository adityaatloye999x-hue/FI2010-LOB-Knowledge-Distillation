# Native C++ ONNX Runtime benchmark

The C++17 executable uses the official ONNX Runtime C++ API. It accepts one FP32 `(1, 100, 40)` CSV input, extracts three logits, and checks them against the Python ONNX Runtime reference before timing.

## Build

1. Install CMake and extract the official ONNX Runtime Windows x64 CPU C++ SDK locally.
2. Configure with `cmake -S experiments/deployment/native -B experiments/deployment/native/build -DONNXRUNTIME_ROOT=<sdk-root> -DCMAKE_BUILD_TYPE=Release`.
3. Build with `cmake --build experiments/deployment/native/build --config Release`.

## Run

Generate Python Runtime reference logits with:

```powershell
.venv_teacher_a_cuda\Scripts\python.exe experiments\deployment\native\make_python_reference.py
```

If the checked batch-1 validation input is absent, first recreate it from the local SHA-verified CF2 training file and frozen exploratory validation endpoints:

```powershell
.venv_teacher_a_cuda\Scripts\python.exe experiments\deployment\native\generate_benchmark_input.py
```

Then run all models under identical CPU settings:

```powershell
powershell -ExecutionPolicy Bypass -File experiments\deployment\native\run_benchmarks.ps1
```

Defaults are one thread, 1,000 warm-up calls and 10,000 timed calls for each of five fresh-process repetitions per model. Model order rotates between repetitions. Each process loads the model and input before timing. The timed request includes creation of the ONNX input tensor wrapper, session execution and copying three logits; it excludes model load, input file I/O and initialization. The raw sample timestamp comes from `std::chrono::steady_clock`.

The aggregation script creates `results/latency_summary.json`, `results/latency_samples_all.csv`, two plots and `results/LATENCY_BENCHMARK_REPORT.md` after all raw repetitions exist. It will fail if fewer than 10,000 samples per model or inconsistent runtime versions are present.

CUDA is not currently available through the installed ONNX Runtime provider list (`CPUExecutionProvider`, `AzureExecutionProvider` only). GPU comparison is therefore skipped; no cross-hardware comparison is produced.
