"""GPU metrics for single-device training benchmarks."""

import json
import os
from pathlib import Path
from threading import Event, Thread

import torch


_GIB = 1024**3


def cuda_peaks():
    count = torch.cuda.device_count()
    allocs = [torch.cuda.max_memory_allocated(i) / _GIB for i in range(count)]
    resvs = [torch.cuda.max_memory_reserved(i) / _GIB for i in range(count)]
    out = {
        "allocated_gib": sum(allocs),
        "reserved_gib": sum(resvs),
    }
    if count > 1:
        out["per_gpu_allocated_gib"] = allocs
        out["per_gpu_reserved_gib"] = resvs
    return out


class GpuPeak:
    """Sample total device usage through NVML, including non-PyTorch memory."""

    def __init__(self, interval=0.02):
        import pynvml

        self.nvml = pynvml
        self.interval = interval
        self.peak_gib = 0.0
        self.process_peak_gib = 0.0
        self.per_gpu_process_peak_gib = []
        self.pid = os.getpid()
        self.stop = Event()

    def _sample(self):
        total_used = 0.0
        total_proc = 0.0
        for idx, handle in enumerate(self.handles):
            used = self.nvml.nvmlDeviceGetMemoryInfo(handle).used / _GIB
            total_used += used
            try:
                procs = self.nvml.nvmlDeviceGetComputeRunningProcesses(handle)
                for proc in procs:
                    if proc.pid == self.pid and proc.usedGpuMemory is not None:
                        p_gib = proc.usedGpuMemory / _GIB
                        total_proc += p_gib
                        self.per_gpu_process_peak_gib[idx] = max(self.per_gpu_process_peak_gib[idx], p_gib)
                        break
            except Exception:
                pass
        self.peak_gib = max(self.peak_gib, total_used)
        self.process_peak_gib = max(self.process_peak_gib, total_proc)

    def _poll(self):
        while not self.stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        self.nvml.nvmlInit()
        try:
            count = torch.cuda.device_count()
            self.handles = [
                self.nvml.nvmlDeviceGetHandleByUUID(str(torch.cuda.get_device_properties(i).uuid))
                for i in range(count)
            ]
            self.per_gpu_process_peak_gib = [0.0] * count
            self._sample()
            self.thread = Thread(target=self._poll, daemon=True)
            self.thread.start()
        except BaseException:
            self.nvml.nvmlShutdown()
            raise
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        try:
            self._sample()
        finally:
            self.nvml.nvmlShutdown()


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)
