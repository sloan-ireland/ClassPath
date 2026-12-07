from __future__ import annotations

import csv
import ctypes
import gc
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter, time
import tracemalloc
from uuid import uuid4

from stable_baselines3.common.callbacks import BaseCallback


def system_memory() -> dict[str, int]:
    """Physical RAM and process current/lifetime peak RSS, all in bytes.

    Windows uses working sets, not commit/pagefile usage. Linux uses MemAvailable
    (not MemFree) and /proc RSS. No optional monitoring dependency is required.
    """
    if sys.platform == "win32":
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "total", "available", "page_total", "page_available",
                    "virtual_total", "virtual_available", "extended_available")]

        class ProcessCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak", "rss", "paged_peak", "paged", "nonpaged_peak",
                    "nonpaged", "pagefile", "pagefile_peak")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        query = kernel.GlobalMemoryStatusEx
        query.argtypes, query.restype = [ctypes.POINTER(MemoryStatus)], wintypes.BOOL
        if not query(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        counters = ProcessCounters()
        counters.cb = ctypes.sizeof(counters)
        process_query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        process_query.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessCounters), wintypes.DWORD]
        process_query.restype = wintypes.BOOL
        if not process_query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return dict(total_bytes=int(status.total), available_bytes=int(status.available),
                    process_rss_bytes=int(counters.rss), peak_rss_bytes=int(counters.peak))
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    if sys.platform.startswith("linux"):
        info = {line.split(":", 1)[0]: int(line.split()[1]) * 1024
                for line in Path("/proc/meminfo").read_text().splitlines()}
        rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        return dict(total_bytes=info["MemTotal"], available_bytes=info["MemAvailable"],
                    process_rss_bytes=rss, peak_rss_bytes=int(peak))
    # Conservative stdlib fallback: no swap is treated as available physical RAM.
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * page
        available = os.sysconf("SC_AVPHYS_PAGES") * page
    except (ValueError, OSError, AttributeError) as exc:
        raise RuntimeError("Available physical RAM cannot be measured on this platform") from exc
    return dict(total_bytes=total, available_bytes=available,
                process_rss_bytes=int(peak), peak_rss_bytes=int(peak))


def estimate_training_memory(catalogs, requests, counts, *, capacity, encoder, training, weights):
    """Measure five short-lived cores; project the complete 1,100-core pool.

    Counts are measured one core at a time by the caller. No Gym pool, model,
    encoder conflict cache or PPO rollout is constructed here. This conservative
    budget is an estimate, not an allocation guarantee. Never choose a subset.
    """
    from .environment import SchedulingEnv
    from .encoders import CANDIDATE_FEATURES, GLOBAL_FEATURES

    rows = [(request, count) for name in ("train", "validation")
            for request, count in zip(requests[name], counts[name])]
    ordered = sorted(rows, key=lambda pair: pair[1])
    indices = sorted({round(i * (len(ordered) - 1) / 4) for i in range(5)})
    samples = []
    if tracemalloc.is_tracing():
        raise RuntimeError("RAM preflight needs exclusive tracemalloc measurement")
    for index in indices:
        request, count = ordered[index]
        gc.collect()
        tracemalloc.start()
        try:
            core = SchedulingEnv(catalogs[request.term], request, preference_weights=weights)
            allocated, peak = tracemalloc.get_traced_memory()
            samples.append(dict(candidate_count=count, python_bytes=allocated, peak_python_bytes=peak))
            del core
        finally:
            tracemalloc.stop()
    gc.collect()
    # Upper sampled core cost, plus adapter request copies and container entries.
    cache = (max(s["python_bytes"] for s in samples) + 16_384) * len(rows)
    meetings = encoder.get("kwargs", {}).get("max_meetings", 4)
    basic = encoder.get("factory") == "app.rl.encoders:BasicEncoder"
    if encoder.get("factory") not in ("app.rl.encoders:BasicEncoder", "app.rl.encoders:SchedulingEncoder"):
        raise ValueError("RAM preflight requires a built-in encoder with a known memory layout")
    observation = ((5 + 2 * capacity) if basic else
                   len(GLOBAL_FEATURES) + capacity * (len(CANDIDATE_FEATURES) + meetings * 4)) * 4
    bitsets = 0 if basic else sum(
        n * (math.ceil(n / 8) + 64 + meetings * 26 + 2) + 4096 for _, n in rows)
    n_steps, batch = training.get("n_steps", 512), training.get("batch_size", 64)
    # Float32 observations/masks/scalars; reserve a second observation buffer for
    # flattening/sampling copies. MaskablePPO stores masks in float32.
    rollout = n_steps * (2 * observation + (capacity + 1) * 4 + 6 * 4)
    widths = training.get("net_arch", (64, 64))
    if basic:
        activations = batch * (observation + sum(widths) * 4) * 4
    else:
        # Meeting embeddings/intermediates, local/global candidate features,
        # actor and critic pooling. x3 reserves saved autograd tensors/gradients.
        floats = capacity * (meetings * (8 + 16 + 16 + 32) + 50 + 115 + sum(widths) + 100)
        activations = batch * (observation + floats * 4) * 3
    torch_overhead = 512 * 1024**2  # model/Adam state, framework workspace and imports
    components = dict(python_core_cache_bytes=cache, encoder_cache_bitsets_bytes=bitsets,
                      ppo_rollout_bytes=rollout, batch_activation_bytes=activations,
                      torch_model_overhead_bytes=torch_overhead)
    subtotal = sum(components.values())
    margin = math.ceil(subtotal * .35) + 256 * 1024**2
    memory = system_memory()
    required = subtotal + margin
    return dict(**memory, components=components, margin_bytes=margin,
                estimated_additional_bytes=required,
                estimated_full_dataset_rss_bytes=memory["process_rss_bytes"] + required,
                sufficient=memory["available_bytes"] >= required, probe_samples=samples,
                request_count=len(rows), observation_bytes=observation,
                assumptions={"core_cost": "largest of five candidate-count quantiles + 16 KiB per request",
                             "encoder": "all request layouts cached; dense worst-case conflict bitsets",
                             "rollout": "two observation copies plus float32 masks and scalars",
                             "activations": "batch candidate/meeting intermediates x3 for autograd",
                             "torch_overhead_bytes": torch_overhead, "fractional_margin": .35,
                             "fixed_margin_bytes": 256 * 1024**2,
                             "limitation": "estimate; other processes and allocator behavior can change RAM"})


class RuntimeMonitorCallback(BaseCallback):
    """Append runtime JSONL/CSV and SB3 TensorBoard scalars every 128 steps.

    OS lifetime peak RSS captures optimization peaks between callbacks without a
    sampler thread. Elapsed time/throughput cover this invocation only; step
    numbers remain checkpoint-global. Console output is flushed immediately.
    """

    def __init__(self, output_dir, start_step=0):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.start_step = int(start_step)
        self.session_id = uuid4().hex
        self.started = perf_counter()
        self.last_step = self.start_step
        self.last_time = self.started

    def _record(self, event):
        now = perf_counter()
        step = int(self.num_timesteps)
        row = dict(timestamp=time(), session_id=self.session_id, event=event,
                   resume_from_step=self.start_step, timesteps=step,
                   elapsed_seconds=max(0., now - self.started),
                   steps_per_second=max(0, step - self.start_step) / max(now - self.started, 1e-9),
                   interval_steps_per_second=max(0, step - self.last_step) / max(now - self.last_time, 1e-9),
                   **system_memory())
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "runtime.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
        path = self.output_dir / "runtime.csv"
        header = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if header:
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
        for key, value in row.items():
            if key not in ("timestamp", "session_id", "event"):
                self.logger.record(f"runtime/{key}", value)
        self.logger.dump(step)
        self.last_step, self.last_time = step, now
        print(f"[runtime] {event} step={step} elapsed={row['elapsed_seconds']:.1f}s "
              f"steps/s={row['steps_per_second']:.2f} "
              f"RSS={row['process_rss_bytes'] / 1024**2:.1f} MiB "
              f"available={row['available_bytes'] / 1024**2:.1f} MiB "
              f"peak={row['peak_rss_bytes'] / 1024**2:.1f} MiB", flush=True)

    def _on_training_start(self):
        self.started = self.last_time = perf_counter()
        self._record("resume" if self.start_step else "training_start")

    def _on_step(self):
        if (self.num_timesteps - self.start_step) % 128 == 0:
            self._record("step")
        return True

    def _on_rollout_end(self):
        self._record("rollout_end")

    def _on_training_end(self):
        self._record("training_end")
