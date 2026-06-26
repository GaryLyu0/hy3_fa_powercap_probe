from __future__ import annotations

from datetime import datetime, timezone
import threading
import time

from .base import TelemetrySample


class MockTelemetrySampler:
    def __init__(self, interval_ms: int = 20):
        self.interval_sec = interval_ms / 1000
        self._samples: list[TelemetrySample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="mock-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def samples(self) -> list[TelemetrySample]:
        return list(self._samples)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._samples.append(
                TelemetrySample(
                    monotonic_timestamp_ns=time.monotonic_ns(),
                    wall_clock_timestamp=datetime.now(timezone.utc).isoformat(),
                    warning="mock telemetry",
                )
            )
            self._stop.wait(self.interval_sec)
