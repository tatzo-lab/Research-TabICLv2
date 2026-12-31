"""時間とピークメモリーの測定。"""

from __future__ import annotations

import ctypes
import os
import statistics
import sys
import threading
import time
from typing import Any, Callable


class _ProcTaskInfo(ctypes.Structure):
    """macOSのproc_taskinfoの最初の2項目。残りは読み飛ばす。"""

    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("rest", ctypes.c_uint8 * 80),
    ]


_LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib") if sys.platform == "darwin" else None


def _rss_mb() -> float:
    """このプロセスのRSS。Linuxは/proc、macOSはlibprocから読む。"""
    if _LIBPROC is not None:
        info = _ProcTaskInfo()
        size = ctypes.sizeof(info)
        # 4はPROC_PIDTASKINFO
        got = _LIBPROC.proc_pidinfo(
            os.getpid(), 4, ctypes.c_uint64(0), ctypes.byref(info), size
        )
        return info.resident_size / 1024**2 if got == size else float("nan")
    with open("/proc/self/statm", "r") as handle:
        pages = int(handle.read().split()[1])
    return pages * 4096 / 1024**2


class _RssSampler:
    """別のスレッドで、一定の間隔でRSSを読む。"""

    def __init__(self, interval: float = 0.05) -> None:
        self.interval = interval
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_RssSampler":
        self.peak = _rss_mb()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.peak = max(self.peak, _rss_mb())

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.peak = max(self.peak, _rss_mb())


def measure(
    call: Callable[[], Any], repeats: int = 3, warmup: int = 1
) -> dict[str, Any]:
    """callをwarmup+repeats回実行し、時間の中央値とピークRSSを求める。

    ウォームアップの時間は、集計から除く。
    """
    for _ in range(warmup):
        call()
    baseline = _rss_mb()
    timings: list[float] = []
    result: Any = None
    with _RssSampler() as sampler:
        for _ in range(repeats):
            start = time.perf_counter()
            result = call()
            timings.append(time.perf_counter() - start)
    return {
        "result": result,
        "seconds_all": timings,
        "seconds_median": statistics.median(timings),
        "rss_baseline_mb": baseline,
        "peak_rss_mb": sampler.peak,
    }
