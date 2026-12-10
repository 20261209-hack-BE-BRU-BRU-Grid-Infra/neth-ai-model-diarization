from collections import defaultdict
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from .engine import SAMPLE_RATE


def normalize(pcm: bytes, rate: int) -> bytes:
    if rate == SAMPLE_RATE:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    common = gcd(rate, SAMPLE_RATE)
    resampled = resample_poly(samples, SAMPLE_RATE // common, rate // common)
    return np.clip(np.rint(resampled), -32768, 32767).astype("<i2").tobytes()


def overlap_duration(segments: list[dict]) -> int:
    changes = defaultdict(int)
    for row in segments:
        changes[row["start_ms"]] += 1
        changes[row["end_ms"]] -= 1
    overlap = active = previous = 0
    for current in sorted(changes):
        if active >= 2:
            overlap += current - previous
        active += changes[current]
        previous = current
    return overlap
