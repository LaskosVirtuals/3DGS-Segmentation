"""Progress lines of the long steps: "<done>/<total>  <s> s/<unit>  ETA <n> min" (app/server.py reads
the count and the ETA from them).

The speed is the median time of the last `window` items, not the average since the start: the
first item (SAM 3 warming up) and a pause (the computer asleep, another program on the GPU) count
as one slow item each and are soon out of the window, so the estimate follows the present speed.
The minutes are rounded up, so the estimate reaches 0 only when the step is done. Until MIN_ITEMS
items are done there is no ETA in the line (the first item alone is mostly warm-up).
"""
from __future__ import annotations

import math
import statistics
import time
from collections import deque


MIN_ITEMS = 3


class Progress:
    def __init__(self, total: int, unit: str = "view", window: int = 20):
        self.total, self.unit = total, unit
        self.times: deque[float] = deque(maxlen=window)
        self.last = time.perf_counter()

    def step(self) -> None:
        """One item finished."""
        now = time.perf_counter()
        self.times.append(now - self.last)
        self.last = now

    def line(self, done: int) -> str:
        """The progress line after `done` items."""
        s = statistics.median(self.times) if self.times else 0.0
        if len(self.times) < MIN_ITEMS and done < self.total:
            return f"{done}/{self.total}  {s:.2f} s/{self.unit}"
        left_min = math.ceil(s * max(0, self.total - done) / 60)
        return f"{done}/{self.total}  {s:.2f} s/{self.unit}  ETA {left_min} min"
