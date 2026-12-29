import os
import time
from pathlib import Path
import psutil
import torch

"""
Codex generated .py : I can't do computer sciences to monitore my models
But hopefuly Ill be able to do it myself later
"""

MIB = 1024**2

def slurm_step():
    job = os.getenv("SLURM_JOB_ID")
    
    if not job:
        return None
    
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if not line.startswith("0::/"):
                continue
            
            path = Path("/sys/fs/cgroup") / line[4:]
            
            for step in (path, *path.parents):
                if not step.name.startswith("step_"):
                    continue
                if step.parent.name in (f"job_{job}", f"job_{job}.scope"):
                    
                    (step / "memory.current").read_text()
                    (step / "cpu.stat").read_text()
                    
                    return step
                
    except OSError:
        pass
    
    return None


class ResourceMonitor:

    def __init__(self, device, profile_every):

        self.device = device
        self.process = psutil.Process()
        self.step = slurm_step()
        self.source = "slurm_step" if self.step else "psutil"

        affinity = (
            len(self.process.cpu_affinity())
            if hasattr(self.process, "cpu_affinity")
            else os.cpu_count()
        )

        self.capacity = min(
            affinity or 1,
            int(os.getenv("SLURM_CPUS_PER_TASK") or affinity or 1)
        )

        self.track_memory = (
            profile_every > 0
            and device.type in ("cuda", "xpu")
            and all(
                hasattr(torch.accelerator, name)
                for name in (
                    "memory_allocated",
                    "memory_reserved",
                    "max_memory_allocated",
                    "max_memory_reserved",
                    "reset_peak_memory_stats"
                )
            )
        )

        self.gpu_peak = self.reserved_peak = self.ram_peak = 0

        self.cpu_by_process = {}
        self.cpu_total = 0.0

        self.cpu_start, _ = self._resources()
        self.last_cpu = self.cpu_start
        self.last_time = time.monotonic()
        
    def _resources(self):

        if self.step:

            stats = dict(
                line.split()
                for line in (self.step / "cpu.stat").read_text().splitlines()
            )

            return (
                int(stats["usage_usec"]) / 1e6,
                int((self.step / "memory.current").read_text())
            )

        rss = 0

        for process in [self.process, *self.process.children(recursive=True)]:

            try:
                with process.oneshot():

                    times = process.cpu_times()

                    rss += process.memory_info().rss

                    key = (process.pid, process.create_time())

                    total = times.user + times.system

                    self.cpu_total += max(
                        0,
                        total - self.cpu_by_process.get(key, 0)
                    )

                    self.cpu_by_process[key] = total

            except psutil.Error:
                continue

        return self.cpu_total, rss
    
    def metrics(self, n_accepted):

        # Retrieve cumulative CPU time and current RAM consumption.
        cpu, ram = self._resources()

        # Record current wall time.
        now = time.monotonic()

        # Initialize the dictionary sent to W&B.
        result = {}

        # Update the highest RAM consumption observed.
        self.ram_peak = max(self.ram_peak, ram)

        if self.step:

            # Retrieve the peak recorded directly by Linux.
            try:
                self.ram_peak = max(
                    self.ram_peak,
                    int((self.step / "memory.peak").read_text())
                )

            except OSError:
                pass

            result["memory/ram_current_MB"] = ram / MIB
            result["memory/ram_peak_MB"] = self.ram_peak / MIB

        else:

            # Local measurements include the main process and workers.
            result["memory/process_tree_rss_MB"] = ram / MIB

            result["memory/process_tree_sampled_peak_rss_MB"] = (
                self.ram_peak / MIB
            )

        # Calculate average CPU usage since the previous measurement.
        if cpu >= self.last_cpu and now > self.last_time:

            used = (cpu - self.last_cpu) / (now - self.last_time)

            result["cpu/used"] = used

            result["cpu/utilization_pct"] = (
                100 * used / self.capacity
            )

            if n_accepted:

                result["cpu/seconds_per_simulation"] = (
                    cpu - self.cpu_start
                ) / n_accepted

        # Store references for the next measurement.
        self.last_time, self.last_cpu = now, cpu

        if self.track_memory:

            self._update_peaks()

            result["memory/gpu_allocated_MB"] = (
                torch.accelerator.memory_allocated(self.device) / MIB
            )

            result["memory/gpu_reserved_MB"] = (
                torch.accelerator.memory_reserved(self.device) / MIB
            )

            result["memory/gpu_peak_allocated_MB"] = (
                self.gpu_peak / MIB
            )

            result["memory/gpu_peak_reserved_MB"] = (
                self.reserved_peak / MIB
            )

        return result
    
    def _update_peaks(self):

        acc = torch.accelerator

        peak = acc.max_memory_allocated(self.device)

        self.gpu_peak = max(self.gpu_peak, peak)

        self.reserved_peak = max(
            self.reserved_peak,
            acc.max_memory_reserved(self.device)
        )

        return peak
    
    def start_model(self):

        if self.device.type != "cpu":
            torch.accelerator.synchronize(self.device)

        if self.track_memory:
            self._update_peaks()

            self.baseline = torch.accelerator.memory_allocated(
                self.device
            )

            torch.accelerator.reset_peak_memory_stats(self.device)

        self.start = time.perf_counter()
        
    def end_model(self, name):

        if self.device.type != "cpu":
            torch.accelerator.synchronize(self.device)

        result = {
            f"time_ms/{name}": (
                time.perf_counter() - self.start
            ) * 1000
        }

        if self.track_memory:
            result[f"peak_extra_MiB/{name}"] = (
                self._update_peaks() - self.baseline
            ) / MIB

        return result