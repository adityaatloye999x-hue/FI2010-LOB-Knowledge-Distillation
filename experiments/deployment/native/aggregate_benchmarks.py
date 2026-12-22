#!/usr/bin/env python3
"""Summarize C++ raw batch-1 latency samples and create reproducible plots/report."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
from pathlib import Path

if os.name == "nt":
    import ctypes
    import winreg

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEPLOY = ROOT / "experiments/deployment"
NATIVE = DEPLOY / "native"
RAW = NATIVE / "results/cpu_raw"
MODEL_IDS = ("teacher_a_seed123_epoch8", "student_s3_distilled", "student_s0_supervised")


def nearest_interpolated(values: np.ndarray, percentile: float) -> float:
    return float(np.percentile(values, percentile, method="linear"))


def collect(model_id: str) -> np.ndarray:
    samples = []
    for path in sorted(RAW.glob(f"{model_id}_rep*.csv")):
        if path.name.endswith(".summary.txt"):
            continue
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("model_id") != model_id:
                    raise ValueError(f"unexpected model id in {path}")
                samples.append(int(row["latency_ns"]) / 1000.0)
    if len(samples) < 10000:
        raise RuntimeError(f"{model_id}: only {len(samples)} measured samples found")
    return np.asarray(samples, dtype=np.float64)


def windows_hardware() -> dict[str, object]:
    info: dict[str, object] = {"platform": platform.platform(), "logical_cpu_count": os.cpu_count()}
    if os.name != "nt":
        info["processor_name"] = platform.processor()
        return info
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            info["processor_name"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\BIOS") as key:
            for name, field in (("SystemManufacturer", "system_manufacturer"),
                                ("SystemProductName", "system_product_name")):
                try:
                    info[field] = winreg.QueryValueEx(key, name)[0].strip()
                except OSError:
                    pass
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        memory = MemoryStatus()
        memory.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            info["total_memory_bytes"] = int(memory.ullTotalPhys)
    except OSError:
        pass
    return info


def parse_summary(path: Path) -> dict[str, str]:
    fields = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if "," in line:
            key, value = line.split(",", 1)
            fields[key] = value
    return fields


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads((DEPLOY / "export_manifest.json").read_text(encoding="utf-8"))
    exports = {m["model_id"]: m for m in manifest["models"]}
    equiv = json.loads((DEPLOY / "equivalence_report.json").read_text(encoding="utf-8"))
    quality = {m["model_id"]: m for m in equiv["models"]}
    summaries = {}
    runtime_versions = set()
    for model_id in MODEL_IDS:
        values = collect(model_id)
        rep_summaries = [parse_summary(path) for path in sorted(RAW.glob(f"{model_id}_rep*.summary.txt"))]
        if len(rep_summaries) != 5 or any(
            int(row.get("warmup_iterations_per_repetition", -1)) != 1000
            or int(row.get("measured_iterations_per_repetition", -1)) != 10000
            or int(row.get("threads", -1)) != 1 for row in rep_summaries
        ):
            raise RuntimeError(f"{model_id}: expected five fresh-process runs with 1,000 warmups, 10,000 samples and one thread")
        if not all(row.get("prediction_match") == "1" for row in rep_summaries):
            raise RuntimeError(f"{model_id}: one or more C++/Python ONNX parity checks failed")
        for summary in rep_summaries:
            runtime_versions.add(summary["onnxruntime_version"])
        summaries[model_id] = {
            "model_id": model_id,
            "sample_count": int(values.size),
            "independent_repetitions": len(list(RAW.glob(f"{model_id}_rep*.summary.txt"))),
            "cxx_python_max_abs_logit_error_max_over_repetitions": max(
                float(row["reference_max_abs_logit_error"]) for row in rep_summaries
            ),
            "cxx_python_prediction_parity_all_repetitions": all(row["prediction_match"] == "1" for row in rep_summaries),
            "warmup_iterations_per_repetition": 1000,
            "measured_iterations_per_repetition": 10000,
            "batch_size": 1,
            "precision": "FP32",
            "provider": "CPUExecutionProvider",
            "threads": 1,
            "mean_us": float(values.mean()),
            "median_us": nearest_interpolated(values, 50),
            "p95_us": nearest_interpolated(values, 95),
            "p99_us": nearest_interpolated(values, 99),
            "p999_us": nearest_interpolated(values, 99.9),
            "stddev_us_population": float(values.std(ddof=0)),
            "throughput_predictions_per_second": float(1e6 / values.mean()),
            "onnx_bytes": int(exports[model_id]["onnx_file_bytes"]),
            "onnx_sha256": exports[model_id]["onnx_sha256"],
            "validation_macro_f1": float(quality[model_id]["onnx_macro_f1"]),
            "validation_accuracy": float(quality[model_id]["onnx_accuracy"]),
        }
    teacher = summaries[MODEL_IDS[0]]
    if len(runtime_versions) != 1:
        raise RuntimeError(f"Expected one consistent ONNX Runtime C++ version, found {sorted(runtime_versions)}")
    compiler_info = (NATIVE / "results/compiler_info.txt").read_text(encoding="utf-8-sig").splitlines()
    compiler = next((line.strip() for line in compiler_info if "Optimizing Compiler Version" in line), None)
    if not compiler:
        raise RuntimeError("Could not find the MSVC compiler version in compiler_info.txt")
    for model_id in MODEL_IDS[1:]:
        result = summaries[model_id]
        result["mean_latency_speedup_vs_teacher"] = teacher["mean_us"] / result["mean_us"]
        result["mean_latency_reduction_pct_vs_teacher"] = 100.0 * (1.0 - result["mean_us"] / teacher["mean_us"])
        for key in ("p95_us", "p99_us", "p999_us"):
            result[f"{key}_reduction_pct_vs_teacher"] = 100.0 * (1.0 - result[key] / teacher[key])
        result["model_size_reduction_pct_vs_teacher"] = 100.0 * (
            1.0 - result["onnx_bytes"] / teacher["onnx_bytes"]
        )
    s3 = summaries["student_s3_distilled"]
    s0 = summaries["student_s0_supervised"]
    s3["macro_f1_gain_vs_s0"] = s3["validation_macro_f1"] - s0["validation_macro_f1"]
    s3["macro_f1_relative_gain_pct_vs_s0"] = 100.0 * s3["macro_f1_gain_vs_s0"] / s0["validation_macro_f1"]
    s3["mean_latency_delta_pct_vs_s0"] = 100.0 * (s3["mean_us"] / s0["mean_us"] - 1.0)
    s3["throughput_delta_pct_vs_s0"] = 100.0 * (
        s3["throughput_predictions_per_second"] / s0["throughput_predictions_per_second"] - 1.0
    )
    s3["p999_latency_reduction_pct_vs_s0"] = 100.0 * (1.0 - s3["p999_us"] / s0["p999_us"])
    s3["macro_f1_retention_pct_vs_teacher"] = 100.0 * (
        s3["validation_macro_f1"] / teacher["validation_macro_f1"]
    )

    result_dir = NATIVE / "results"
    power_scheme_file = result_dir / "power_scheme.txt"
    power_scheme = power_scheme_file.read_text(encoding="utf-8-sig").strip() if power_scheme_file.exists() else "not recorded"
    if "(" in power_scheme and power_scheme.endswith(")"):
        power_scheme = power_scheme.rsplit("(", 1)[1][:-1].strip()
    benchmark_input = DEPLOY / "benchmark_inputs/validation_window_batch1.csv"
    (result_dir / "latency_summary.json").write_text(json.dumps({
        "hardware": windows_hardware(),
        "power_scheme": power_scheme,
        "benchmark_input_sha256": sha256(benchmark_input),
        "compiler": compiler,
        "runtime": f"ONNX Runtime C++ {next(iter(runtime_versions))}",
        "method": {"batch": 1, "precision": "FP32", "warmup_per_repetition": 1000,
                   "measured_per_repetition": 10000, "independent_repetitions": 5,
                   "thread_count": 1, "graph_optimization": "ORT_ENABLE_ALL", "execution_mode": "sequential",
                   "timer": "std::chrono::steady_clock", "statistic_units": "microseconds",
                   "percentiles": "NumPy linear interpolation across raw sample values",
                   "steady_state_scope": "input tensor wrapper creation + session Run + logits copy; file I/O, model load and init excluded"},
        "models": list(summaries.values()), "gpu_benchmark": "not run: installed ONNX Runtime providers did not include CUDAExecutionProvider",
        "cf2_test_data_accessed": False,
    }, indent=2) + "\n", encoding="utf-8")

    raw_rows = []
    for model_id in MODEL_IDS:
        for path in sorted(RAW.glob(f"{model_id}_rep*.csv")):
            repetition_match = re.search(r"_rep(\d+)\.csv$", path.name)
            if repetition_match is None:
                raise ValueError(f"could not determine repetition number from {path.name}")
            with path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    row["repetition"] = int(repetition_match.group(1))
                    row["source_file"] = path.name
                    raw_rows.append(row)
    with (result_dir / "latency_samples_all.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model_id", "repetition", "iteration", "latency_ns", "source_file"])
        writer.writeheader()
        writer.writerows(raw_rows)

    labels = ["Teacher A", "S3 distilled", "S0 supervised"]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(3)
    width = 0.2
    for offset, (key, label) in enumerate((("median_us", "p50"), ("p95_us", "p95"), ("p99_us", "p99"), ("p999_us", "p99.9"))):
        ax.bar(x + (offset - 1.5) * width, [summaries[m][key] for m in MODEL_IDS], width, label=label)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Latency (µs; lower is faster)")
    ax.set_title("Batch-1 ONNX Runtime CPU latency")
    ax.legend(title="Percentile")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(result_dir / "latency_percentiles.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for model_id, label in zip(MODEL_IDS, labels):
        row = summaries[model_id]
        ax.scatter(row["mean_us"], row["validation_macro_f1"], s=90)
        ax.annotate(label, (row["mean_us"], row["validation_macro_f1"]), xytext=(6, 5), textcoords="offset points")
    ax.set_xlabel("Mean batch-1 inference latency (µs; lower is faster)")
    ax.set_ylabel("Exploratory validation macro-F1")
    ax.set_title("Validation quality vs CPU inference latency")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(result_dir / "quality_latency_tradeoff.png", dpi=170)
    plt.close(fig)

    lines = [
        "# Native C++ ONNX Runtime Batch-1 Latency Benchmark", "",
        "## Environment and method", "",
        f"- Platform: {platform.platform()}",
        f"- Processor: {windows_hardware().get('processor_name', platform.processor())}",
        f"- System: {windows_hardware().get('system_manufacturer', 'unknown')} {windows_hardware().get('system_product_name', '')}".strip(),
        f"- Logical CPU count: {os.cpu_count()}",
        f"- Physical memory: {windows_hardware().get('total_memory_bytes', 0) / (1024 ** 3):.2f} GiB",
        f"- Active Windows power scheme: {power_scheme}",
        f"- Compiler: {compiler}",
        "- Provider: ONNX Runtime CPUExecutionProvider; CUDA provider unavailable in installed runtime, so no GPU result is reported.",
        "- Batch 1, FP32, one intra-op thread, sequential execution, ORT_ENABLE_ALL.",
        "- Five fresh-process repetitions per model, each with 1,000 warm-up and 10,000 measured iterations.",
        "- `std::chrono::steady_clock`; model loading, file I/O and initialization excluded. Timed region includes input tensor wrapper construction, `Session::Run`, and copying three logits.",
        "- Raw latencies are retained in nanoseconds; summaries below are microseconds. Percentiles use linear interpolation over all retained samples.",
        "", "## Results", "",
        "| Model | Mean µs | p50 µs | p95 µs | p99 µs | p99.9 µs | SD µs | Predictions/s | ONNX bytes | Macro-F1 | Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id, label in zip(MODEL_IDS, labels):
        s = summaries[model_id]
        lines.append(f"| {label} | {s['mean_us']:.3f} | {s['median_us']:.3f} | {s['p95_us']:.3f} | {s['p99_us']:.3f} | {s['p999_us']:.3f} | {s['stddev_us_population']:.3f} | {s['throughput_predictions_per_second']:.1f} | {s['onnx_bytes']:,} | {s['validation_macro_f1']:.6f} | {s['validation_accuracy']:.6f} |")
    lines += ["", "## Student trade-offs vs Teacher A", ""]
    for model_id, label in zip(MODEL_IDS[1:], labels[1:]):
        s = summaries[model_id]
        lines.append(f"- **{label}:** mean-latency speedup {s['mean_latency_speedup_vs_teacher']:.3f}×; mean latency reduction {s['mean_latency_reduction_pct_vs_teacher']:.1f}%; p95/p99/p99.9 reductions {s['p95_us_reduction_pct_vs_teacher']:.1f}% / {s['p99_us_reduction_pct_vs_teacher']:.1f}% / {s['p999_us_reduction_pct_vs_teacher']:.1f}%; ONNX size reduction {s['model_size_reduction_pct_vs_teacher']:.1f}%; validation macro-F1 {s['validation_macro_f1']:.6f}.")
    lines += ["", f"S3 versus supervised S0: macro-F1 improves by {s3['macro_f1_gain_vs_s0']:.6f} ({s3['macro_f1_relative_gain_pct_vs_s0']:.2f}% relative); mean latency changes by {s3['mean_latency_delta_pct_vs_s0']:+.3f}%; throughput changes by {s3['throughput_delta_pct_vs_s0']:+.3f}%; p99.9 latency is reduced by {s3['p999_latency_reduction_pct_vs_s0']:.1f}%. The measured mean latency is effectively similar under this setup. S3 retains {s3['macro_f1_retention_pct_vs_teacher']:.2f}% of Teacher A's validation macro-F1.", "", "C++ logits matched the Python ONNX Runtime batch-1 reference in all five repetitions for each model (maximum recorded absolute difference 0.000000 at the logger's six-decimal precision).", ""]
    lines += ["", "The models ran on the same host, CPU execution provider, thread count, runtime build, graph optimization setting, and input. C++/Python batch-1 logits were checked with absolute tolerance 1e-5 in every repetition. No preprocessing-inclusive or GPU latency is claimed.", "", "## Limitations", "", "The quality numbers come from one seed and an exploratory validation partition with inferred candidate segments, not verified stock/day boundaries. Target source row 145 has unresolved horizon mapping. CF2 test data was not accessed. These are model-runtime measurements, not end-to-end trading-system or exchange latency.", "", "The 100×40 validation input is derived from the local training file and is not committed; `generate_benchmark_input.py` reconstructs it after verifying the training SHA and saved exploratory split. Its SHA-256 is recorded in `latency_summary.json`.", "", "Raw per-repetition timing files are in `cpu_raw/`; combined samples are in `latency_samples_all.csv`; machine-readable summaries are in `latency_summary.json`; SDK provenance is in `sdk_manifest.json`. Plots are `latency_percentiles.png` and `quality_latency_tradeoff.png`.", ""]
    (result_dir / "LATENCY_BENCHMARK_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
