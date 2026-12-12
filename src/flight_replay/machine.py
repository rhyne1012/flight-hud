"""The machine a command runs on: the CPUs it may use and how busy they are."""

from __future__ import annotations

import os


def usable_cpus() -> int:
    """CPUs this process may run on: fewer than the machine has when it is
    limited to some of them (taskset, a container, a batch system)."""
    count = getattr(os, "process_cpu_count", None)  # Python 3.13
    if count is not None:
        return count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


def load_average() -> float:
    """Processes running or waiting over the last minute (0 where unknown)."""
    return os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0


def jobs_note(jobs: int, free_gpu_mb: float | None = None, gpu_mb_per_job: float = 0.0,
              low_gpu_mb: float = 0.0) -> str:  # fmt: skip
    """One line on the jobs used and the machine, with a hint to use fewer when
    the CPUs this process may use are already busy or GPU memory is short
    (nothing changes by itself)."""
    cores = usable_cpus()
    load = load_average()
    text = f"{jobs} job{'s' if jobs != 1 else ''}: {cores} CPUs usable, load average {load:.1f}"
    if free_gpu_mb is not None:
        text += f", {free_gpu_mb / 1024:.1f} GB GPU memory free"
    hints = []
    if jobs > 1 and load > cores:
        hints.append("the CPU is busy")
    if free_gpu_mb is not None and jobs > 1 and free_gpu_mb - jobs * gpu_mb_per_job < low_gpu_mb:
        hints.append(f"GPU memory is short (about {gpu_mb_per_job:.0f} MB a job)")
    if hints:
        text += f". {' and '.join(hints).capitalize()}: consider a lower --jobs"
    return text
