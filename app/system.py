"""CPU / memory sampling for the UI's load meters.

Container-aware: inside Docker with --cpus / --memory limits (cgroup v2 or v1), CPU is reported as a
share of the allowed cores and memory against the container limit instead of the host totals.
"""
import threading
import time
from collections import deque

import psutil


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def cgroup_limits():
    """(cpu cores allowed or None, memory limit in bytes or None)."""
    cpu = None
    v = _read("/sys/fs/cgroup/cpu.max")                       # cgroup v2: "<quota> <period>" or "max <period>"
    if v and not v.startswith("max"):
        q, p = v.split()[:2]
        cpu = int(q) / int(p)
    else:
        q, p = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q and p and q.lstrip("-").isdigit() and int(q) > 0:
            cpu = int(q) / int(p)
    mem = None
    v = _read("/sys/fs/cgroup/memory.max") or _read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if v and v.isdigit() and int(v) < (1 << 60):
        mem = int(v)
    return cpu, mem


def cgroup_memory_used():
    v = _read("/sys/fs/cgroup/memory.current") or _read("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    return int(v) if v and v.isdigit() else None


class Monitor:
    """Samples once per `interval` seconds into a ring buffer; listeners get every sample."""

    def __init__(self, interval=1.0, keep=300):
        self.interval = interval
        self.proc = psutil.Process()
        self.logical = psutil.cpu_count(logical=True) or 1
        self.cpu_limit, self.mem_limit = cgroup_limits()
        self.cores = min(self.logical, self.cpu_limit) if self.cpu_limit else self.logical
        self.history = deque(maxlen=keep)
        self.listeners = []
        self.proc.cpu_percent(None)                 # prime the counters (first call always returns 0)
        psutil.cpu_percent(None)
        psutil.cpu_percent(None, percpu=True)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            time.sleep(self.interval)
            try:
                s = self.sample()
            except Exception:  # noqa: BLE001 - a failed sample must never kill the sampler
                continue
            self.history.append(s)
            for fn in list(self.listeners):
                fn(s)

    def sample(self):
        vm = psutil.virtual_memory()
        proc_cpu = self.proc.cpu_percent(None)      # % of ONE core; 400 = four cores busy
        used = cgroup_memory_used() if self.mem_limit else None
        total = self.mem_limit or vm.total
        used = used if used is not None else vm.total - vm.available
        return {
            "t": round(time.time(), 2),
            "cpu": round(min(100.0, proc_cpu / self.cores), 1),   # this server, % of the cores it may use
            "cores_busy": round(proc_cpu / 100, 2),
            "system_cpu": round(psutil.cpu_percent(None), 1),
            "per_core": [round(x) for x in psutil.cpu_percent(None, percpu=True)],
            "rss_mb": round(self.proc.memory_info().rss / 2 ** 20, 1),
            "mem_used_mb": round(used / 2 ** 20),
            "mem_total_mb": round(total / 2 ** 20),
            "mem_pct": round(100 * used / total, 1),
            "threads": self.proc.num_threads(),
        }

    def info(self):
        return {"cores": round(self.cores, 2), "logical_cpus": self.logical,
                "cpu_limit": self.cpu_limit, "mem_limit_mb": round(self.mem_limit / 2 ** 20) if self.mem_limit else None,
                "container_limits": bool(self.cpu_limit or self.mem_limit), "interval": self.interval}

    def latest(self):
        return self.history[-1] if self.history else None

    def snapshot(self, seconds=120):
        cut = time.time() - seconds
        hist = [{"t": s["t"], "cpu": s["cpu"], "mem_pct": s["mem_pct"], "rss_mb": s["rss_mb"]}
                for s in self.history if s["t"] >= cut]
        return {"info": self.info(), "latest": self.latest(), "history": hist}
