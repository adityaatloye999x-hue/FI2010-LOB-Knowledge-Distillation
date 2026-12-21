"""Sample Windows RAM and NVIDIA GPU usage during Student ablation training."""
from __future__ import annotations

import csv
import ctypes
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/results/student_ablation"
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
PATH = OUT / f"resource_samples_{STAMP}.csv"


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def sample() -> dict:
    mem = MEMORYSTATUSEX()
    mem.dwLength = ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
        raise ctypes.WinError(ctypes.get_last_error())
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=10)
    values = [value.strip() for value in gpu.stdout.splitlines()[0].split(",")]
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "ram_total_mib": round(mem.ullTotalPhys / 2**20, 1),
            "ram_available_mib": round(mem.ullAvailPhys / 2**20, 1),
            "ram_used_mib": round((mem.ullTotalPhys - mem.ullAvailPhys) / 2**20, 1),
            "gpu_utilization_pct": values[0], "gpu_memory_used_mib": values[1],
            "gpu_memory_total_mib": values[2], "gpu_power_w": values[3]}


print(f"RESOURCE_LOG={PATH}", flush=True)
try:
    while True:
        row = sample()
        new = not PATH.exists()
        with PATH.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(f"RAM {row['ram_available_mib']:.0f}/{row['ram_total_mib']:.0f} MiB available; "
              f"GPU {row['gpu_utilization_pct']}% {row['gpu_memory_used_mib']}/{row['gpu_memory_total_mib']} MiB",
              flush=True)
        time.sleep(5)
except KeyboardInterrupt:
    print(f"RESOURCE_LOG_SAVED={PATH}", flush=True)
