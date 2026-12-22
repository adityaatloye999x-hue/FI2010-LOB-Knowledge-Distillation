# Native C++ ONNX Runtime Batch-1 Latency Benchmark

## Environment and method

- Platform: Windows-11-10.0.26300-SP0
- Processor: 13th Gen Intel(R) Core(TM) i7-13650HX
- System: ASUSTeK COMPUTER INC. ROG Strix G614JV_G614JV
- Logical CPU count: 20
- Physical memory: 15.62 GiB
- Active Windows power scheme: Silent
- Compiler: Microsoft (R) C/C++ Optimizing Compiler Version 19.50.35728 for x64
- Provider: ONNX Runtime CPUExecutionProvider; CUDA provider unavailable in installed runtime, so no GPU result is reported.
- Batch 1, FP32, one intra-op thread, sequential execution, ORT_ENABLE_ALL.
- Five fresh-process repetitions per model, each with 1,000 warm-up and 10,000 measured iterations.
- `std::chrono::steady_clock`; model loading, file I/O and initialization excluded. Timed region includes input tensor wrapper construction, `Session::Run`, and copying three logits.
- Raw latencies are retained in nanoseconds; summaries below are microseconds. Percentiles use linear interpolation over all retained samples.

## Results

| Model | Mean µs | p50 µs | p95 µs | p99 µs | p99.9 µs | SD µs | Predictions/s | ONNX bytes | Macro-F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher A | 12796.600 | 13539.550 | 15408.200 | 17024.063 | 47559.226 | 3850.087 | 78.1 | 1,488,372 | 0.426873 | 0.587007 |
| S3 distilled | 3325.211 | 3257.700 | 4297.625 | 5078.805 | 8365.725 | 638.207 | 300.7 | 246,904 | 0.385609 | 0.464526 |
| S0 supervised | 3322.207 | 3245.100 | 4249.605 | 5065.904 | 8832.703 | 643.016 | 301.0 | 246,904 | 0.350023 | 0.425893 |

## Student trade-offs vs Teacher A

- **S3 distilled:** mean-latency speedup 3.848×; mean latency reduction 74.0%; p95/p99/p99.9 reductions 72.1% / 70.2% / 82.4%; ONNX size reduction 83.4%; validation macro-F1 0.385609.
- **S0 supervised:** mean-latency speedup 3.852×; mean latency reduction 74.0%; p95/p99/p99.9 reductions 72.4% / 70.2% / 81.4%; ONNX size reduction 83.4%; validation macro-F1 0.350023.

S3 versus supervised S0: macro-F1 improves by 0.035586 (10.17% relative); mean latency changes by +0.090%; throughput changes by -0.090%; p99.9 latency is reduced by 5.3%. The measured mean latency is effectively similar under this setup. S3 retains 90.33% of Teacher A's validation macro-F1.

C++ logits matched the Python ONNX Runtime batch-1 reference in all five repetitions for each model (maximum recorded absolute difference 0.000000 at the logger's six-decimal precision).


The models ran on the same host, CPU execution provider, thread count, runtime build, graph optimization setting, and input. C++/Python batch-1 logits were checked with absolute tolerance 1e-5 in every repetition. No preprocessing-inclusive or GPU latency is claimed.

## Limitations

The quality numbers come from one seed and an exploratory validation partition with inferred candidate segments, not verified stock/day boundaries. Target source row 145 has unresolved horizon mapping. CF2 test data was not accessed. These are model-runtime measurements, not end-to-end trading-system or exchange latency.

The 100×40 validation input is derived from the local training file and is not committed; `generate_benchmark_input.py` reconstructs it after verifying the training SHA and saved exploratory split. Its SHA-256 is recorded in `latency_summary.json`.

Raw per-repetition timing files are in `cpu_raw/`; combined samples are in `latency_samples_all.csv`; machine-readable summaries are in `latency_summary.json`; SDK provenance is in `sdk_manifest.json`. Plots are `latency_percentiles.png` and `quality_latency_tradeoff.png`.
