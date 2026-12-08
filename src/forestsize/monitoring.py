"""Resource monitoring for a ForestSize training run.

Use a Slurm step's cgroup v2 when identifiable; otherwise use psutil.
All *_MB metrics use MiB, consistent with the existing GPU metrics.
The background thread only samples; W&B logging stays in the training thread.
"""

import os
import re
import threading
import time
from pathlib import Path

import psutil


MIB = 1024**2


def _read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return None


def _integer(path):
    value = _read(path)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None  # includes the cgroup value 'max'


def _counters(path):
    values = {}
    for line in (_read(path) or "").splitlines():
        fields = line.split()
        if len(fields) == 2:
            try:
                values[fields[0]] = int(fields[1])
            except ValueError:
                pass
    return values


def _pressure_total(path):
    for line in (_read(path) or "").splitlines():
        if line.startswith("some "):
            for field in line.split():
                if field.startswith("total="):
                    try:
                        return int(field.split("=", 1)[1]) / 1e6
                    except ValueError:
                        return None
    return None


def _unescape_mount(value):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), value)


def _slurm_step_cgroup():
    """Return (step directory, mount point), never the whole node's cgroup."""
    if not os.environ.get("SLURM_JOB_ID"):
        return None, None
    relative = None
    for line in (_read(Path("/proc/self/cgroup")) or "").splitlines():
        if line.startswith("0::"):
            relative = Path(line[3:])
            break
    if relative is None:
        return None, None
    # Slurm cgroup v2 normally uses job_<id>/step_<id>/user/task_<id>.
    parts = relative.parts
    job_indices = [i for i, p in enumerate(parts) if re.fullmatch(r"job_\d+(?:\.scope)?", p)]
    if not job_indices:
        return None, None
    job_index = job_indices[-1]
    step_indices = [i for i in range(job_index + 1, len(parts))
                    if re.fullmatch(r"step_[\w.-]+", parts[i])]
    if not step_indices:
        return None, None
    step = Path(*parts[:step_indices[0] + 1])
    for line in (_read(Path("/proc/self/mountinfo")) or "").splitlines():
        left, sep, right = line.partition(" - ")
        fields = left.split()
        if not sep or not right.startswith("cgroup2 ") or len(fields) < 5:
            continue
        root = Path(_unescape_mount(fields[3]))
        mount = Path(_unescape_mount(fields[4]))
        try:
            directory = mount / step.relative_to(root)
        except ValueError:
            continue
        if _integer(directory / "memory.current") is not None and "usage_usec" in _counters(directory / "cpu.stat"):
            return directory, mount
    return None, None


def _ancestors(directory, mount):
    while True:
        yield directory
        if directory == mount or directory.parent == directory:
            break
        directory = directory.parent


def _cpu_affinity(process):
    try:
        return len(process.cpu_affinity())
    except (AttributeError, NotImplementedError, psutil.Error, OSError):
        return os.cpu_count() or 1


class ResourceMonitor:
    """Sample every interval seconds and at each batch boundary.

    Instantiate before constructing the DataLoader iterator, but start the
    thread only afterwards, to avoid introducing a new thread before fork.
    CPU and pressure rates use elapsed wall time between batch snapshots.
    """

    def __init__(self, interval=10.0, *, pss_interval=30.0, process=None):
        if interval <= 0 or pss_interval <= 0:
            raise ValueError("monitoring intervals must be positive")
        self.interval = float(interval)
        self.process = psutil.Process() if process is None else process
        self.pss_interval = float(pss_interval)
        self._pss_sample = {}
        self._pss_at = None
        self._pss_duration = None
        self.directory, self.mount = _slurm_step_cgroup()
        self.source = "slurm_step_cgroup_v2" if self.directory else "psutil_process_tree"
        self.allocated = _cpu_affinity(self.process)
        self.capacity = float(self.allocated)
        self.limit = None
        if self.directory:
            limits = []
            for directory in _ancestors(self.directory, self.mount):
                limit = _integer(directory / "memory.max")
                if limit is not None and limit > 0:
                    limits.append(limit)
                fields = (_read(directory / "cpu.max") or "").split()
                if len(fields) == 2 and fields[0] != "max":
                    try:
                        quota = int(fields[0]) / int(fields[1])
                        if quota > 0:
                            self.capacity = min(self.capacity, quota)
                    except (ValueError, ZeroDivisionError):
                        pass
            self.limit = min(limits, default=None)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._wall_start = time.time()
        self._seen_cpu = {}
        self._tree_cpu = 0.0
        self._peaks = {}
        self._baseline = self._sample()
        self._previous = self._baseline

    @property
    def config(self):
        return {
            "resource_monitor_source": self.source,
            "resource_monitor_interval_seconds": self.interval,
            "resource_monitor_cgroup": str(self.directory) if self.directory else None,
            "resource_monitor_cpu_capacity": self.capacity,
            "resource_monitor_memory_unit": "MiB",
            "resource_monitor_pss_interval_seconds": self.pss_interval,
            "resource_monitor_pss_scope": "process_tree" if not self.directory else None,
        }

    def _process_tree(self):
        """Sample RSS sum and CPU deltas; RSS double-counts shared pages.

        CPU is a lower bound when children exit between samples. PID plus
        creation time prevents accidentally attributing a reused PID's CPU.
        """
        tree_ok = True
        try:
            children = self.process.children(recursive=True)
        except (psutil.Error, OSError):
            children = []
            tree_ok = False
        processes = [self.process, *children]
        rss = 0
        current = {}
        for process in processes:
            try:
                with process.oneshot():
                    key = (process.pid, process.create_time())
                    cpu = process.cpu_times()
                    memory = process.memory_info().rss
                total = cpu.user + cpu.system
                previous = self._seen_cpu.get(key)
                if previous is not None:
                    self._tree_cpu += max(0.0, total - previous)
                elif key[1] >= self._wall_start:
                    self._tree_cpu += total
                current[key] = total
                rss += memory
            except (psutil.Error, OSError):
                continue
        self._seen_cpu.update(current)
        if (self._pss_at is None
                or time.monotonic() - self._pss_at >= self.pss_interval
                or len(processes) != self._pss_sample.get("pss_expected")):
            started = time.monotonic()
            pss = uss = covered = 0
            snapshot = {"pss_expected": len(processes)}
            for process in processes:
                try:
                    info = process.memory_full_info()
                    private, proportional = info.uss, info.pss
                    if process.pid == self.process.pid:
                        snapshot.update(main_pss=proportional, main_uss=private)
                    pss += proportional
                    uss += private
                    covered += 1
                except (psutil.Error, OSError, AttributeError, NotImplementedError):
                    continue
            snapshot["pss_covered"] = covered
            snapshot["pss_complete"] = int(tree_ok and covered == len(processes))
            if snapshot["pss_complete"]:
                snapshot.update(tree_pss=pss, tree_uss=uss)
            self._pss_at = time.monotonic()
            self._pss_duration = self._pss_at - started
            self._pss_sample = snapshot
        result = dict(self._pss_sample)
        result.update(tree_rss=rss, processes=len(current), cpu=self._tree_cpu,
                      pss_age=time.monotonic() - self._pss_at,
                      pss_duration=self._pss_duration)
        return result

    def _sample(self):
        sample = {"time": time.monotonic()}
        try:
            sample["main_rss"] = self.process.memory_info().rss
        except (psutil.Error, OSError):
            pass
        if self.directory:
            directory = self.directory
            sample.update({
                "ram": _integer(directory / "memory.current"),
                "ram_peak": _integer(directory / "memory.peak"),
                "pids": _integer(directory / "pids.current"),
                "cpu_pressure": _pressure_total(directory / "cpu.pressure"),
                "memory_pressure": _pressure_total(directory / "memory.pressure"),
            })
            cpu = _counters(directory / "cpu.stat").get("usage_usec")
            if cpu is not None:
                sample["cpu"] = cpu / 1e6
            events = _counters(directory / "memory.events")
            for key in ("oom", "oom_kill"):
                if key in events:
                    sample[key] = events[key]
        else:
            sample.update(self._process_tree())
            try:
                sample["node_available"] = psutil.virtual_memory().available
            except (psutil.Error, OSError):
                pass
        sample = {key: value for key, value in sample.items() if value is not None}
        for key in ("main_rss", "ram", "ram_peak", "tree_rss", "main_pss", "main_uss", "tree_pss", "tree_uss"):
            if key in sample:
                self._peaks[key] = max(self._peaks.get(key, 0), sample[key])
        return sample

    def _sample_periodically(self):
        while not self._stop.wait(self.interval):
            with self._lock:
                self._sample()

    def __enter__(self):
        self._thread = threading.Thread(target=self._sample_periodically,
                                        name="forestsize-monitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        return False

    def metrics(self, n_accepted):
        """Return a batch snapshot. Only the main thread should call this."""
        with self._lock:
            now = self._sample()
            peaks = dict(self._peaks)
            previous = self._previous
            self._previous = now
        result = {"cpu/allocated": self.allocated, "cpu/capacity": self.capacity}
        for key, name in (("main_rss", "main_process_rss"),
                          ("ram", "ram_current"), ("ram_peak", "ram_peak"),
                          ("tree_rss", "process_tree_rss"),
                          ("tree_pss", "process_tree_pss"),
                          ("tree_uss", "process_tree_uss"),
                          ("main_pss", "main_process_pss"),
                          ("main_uss", "main_process_uss"),
                          ("node_available", "node_available")):
            if key in now:
                result[f"memory/{name}_MB"] = now[key] / MIB
        for key, name in (("main_rss", "main_process_peak_rss"),
                          ("ram", "ram_sampled_peak"),
                          ("tree_rss", "process_tree_sampled_peak_rss"),
                          ("tree_pss", "process_tree_sampled_peak_pss"),
                          ("tree_uss", "process_tree_sampled_peak_uss"),
                          ("main_pss", "main_process_sampled_peak_pss"),
                          ("main_uss", "main_process_sampled_peak_uss")):
            if key in peaks:
                result[f"memory/{name}_MB"] = peaks[key] / MIB
        for key, name in (("pss_age", "pss_sample_age_seconds"),
                          ("pss_duration", "pss_sample_duration_seconds"),
                          ("pss_expected", "pss_processes_expected"),
                          ("pss_covered", "pss_processes_measured"),
                          ("pss_complete", "pss_sample_complete")):
            if key in now:
                result[f"memory/{name}"] = now[key]
        if self.limit is not None:
            result["memory/ram_limit_MB"] = self.limit / MIB
            if "ram" in now:
                result["memory/ram_utilization_pct"] = 100 * now["ram"] / self.limit
        for key, name in (("pids", "pids_current"), ("processes", "process_tree_count")):
            if key in now:
                result[f"system/{name}"] = now[key]
        for key in ("oom", "oom_kill"):
            if key in now and key in self._baseline:
                result[f"memory/{key}_events"] = max(0, now[key] - self._baseline[key])
        if "cpu" in now and "cpu" in self._baseline:
            cpu_time = max(0.0, now["cpu"] - self._baseline["cpu"])
            result["cpu/time_seconds"] = cpu_time
            if n_accepted > 0:
                result["cpu/seconds_per_simulation"] = cpu_time / n_accepted
        elapsed = now["time"] - previous["time"]
        if elapsed > 0:
            if "cpu" in now and "cpu" in previous:
                used = max(0.0, now["cpu"] - previous["cpu"]) / elapsed
                result["cpu/used"] = used
                result["cpu/utilization_pct"] = 100 * used / self.capacity
            for key, name in (("cpu_pressure", "cpu"), ("memory_pressure", "memory")):
                if key in now and key in previous:
                    result[f"{name}/pressure_some_pct"] = 100 * max(0.0, now[key] - previous[key]) / elapsed
        return result
