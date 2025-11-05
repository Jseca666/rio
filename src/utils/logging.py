import time
from contextlib import contextmanager
@contextmanager
def timer(rec, key):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        rec[key] = rec.get(key, 0.0) + (time.perf_counter() - t0)
