"""Cooperative pause and resource settings shared by experiment subprocesses."""

from __future__ import annotations

import os
import time
from pathlib import Path

PAUSED_EXIT = 75


class ExperimentPaused(Exception):
    pass


class Runtime:
    def __init__(self) -> None:
        marker = os.environ.get("DIT_EXPERIMENT_PAUSE")
        self.marker = Path(marker) if marker else None
        self.duty = float(os.environ.get("DIT_EXPERIMENT_GPU_DUTY", "100")) / 100
        self.device = None
        self.torch = None

    @property
    def managed(self) -> bool:
        return self.marker is not None

    @property
    def pause_requested(self) -> bool:
        return self.marker is not None and self.marker.exists()

    def check_pause(self) -> None:
        if self.pause_requested:
            raise ExperimentPaused

    def configure(self, torch, device) -> None:
        if not self.managed:
            return

        self.torch = torch
        self.device = device
        torch.set_num_threads(int(os.environ["DIT_EXPERIMENT_CPU_THREADS"]))
        torch.set_num_interop_threads(1)
        if device.type == "cuda":
            limit = int(os.environ["DIT_EXPERIMENT_VRAM_MIB"]) * 1024**2
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(limit / total, 1.0), device)

    def yield_gpu(self, started: float) -> None:
        if self.device is None or self.device.type != "cuda" or self.duty >= 1:
            return

        self.torch.cuda.synchronize(self.device)
        elapsed = time.monotonic() - started
        until = time.monotonic() + elapsed * (1 / self.duty - 1)
        while not self.pause_requested:
            remaining = until - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(remaining, 0.1))
