"""Correlate slow HTTP requests with event-loop stalls and Python GC pauses."""

import asyncio
import gc
import logging
import time
from collections import deque

from prometheus_client import Gauge, Histogram

BOUNDS = (.001, .005, .01, .025, .05, .1, .2, .3, .5, 1, 2.5, 5)
loop_lag = Histogram(
    "openrec_rank_event_loop_lag_seconds", "Delay beyond the 50 ms heartbeat", buckets=BOUNDS
)
frozen_objects = Gauge(
    "openrec_rank_gc_frozen_objects", "Objects in the Python permanent generation"
)
frozen_objects.set_function(gc.get_freeze_count)
gc_pause = Histogram(
    "openrec_rank_gc_pause_seconds", "Python cyclic garbage collection duration",
    ["generation"], buckets=BOUNDS,
)


async def monitor():
    # Avoid logging, I/O and metric locks inside the collector callback.
    pauses = deque(maxlen=1024)
    started = 0.0

    def record(phase, info):
        nonlocal started
        if phase == "start":
            started = time.monotonic()
        elif started:
            pauses.append((info["generation"], time.monotonic() - started))
            started = 0.0

    gc.callbacks.append(record)
    try:
        while True:
            before = time.monotonic()
            await asyncio.sleep(.05)
            lag = max(0, time.monotonic() - before - .05)
            loop_lag.observe(lag)
            while pauses:
                generation, duration = pauses.popleft()
                gc_pause.labels(str(generation)).observe(duration)
                if duration >= .1:
                    logging.warning("rank_gc generation=%d seconds=%.3f", generation, duration)
            if lag >= .1:
                logging.warning("rank_event_loop_lag seconds=%.3f", lag)
    finally:
        gc.callbacks.remove(record)
