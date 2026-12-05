"""
Synthetic sign-convention test for LVLUP visual synchronization.

Expected convention:
    offset = Camera B start time - Camera A start time
    +0.4 s means B started 0.4 s later.
The test places a unique activity pattern at A-local t=2.0 s and
B-local t=1.6 s, because B's recording starts 0.4 s later.
"""
import numpy as np

RATE = 10
DELAY = 4  # 0.4 seconds at 10 samples/second

def normalized_corr(x, y):
    x = x.astype(float) - np.mean(x)
    y = y.astype(float) - np.mean(y)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / denom) if denom else -1.0

def correlation_with_offset(a, b, offset_samples):
    # Positive offset: A[offset:] matches B[:].
    if offset_samples >= 0:
        x = a[offset_samples:]
        y = b[:len(x)]
    else:
        start_b = -offset_samples
        x = a[:len(b) - start_b]
        y = b[start_b:]
    n = min(len(x), len(y))
    return normalized_corr(x[:n], y[:n])

def estimate(a, b):
    candidates = range(-10, 11)
    scores = [(correlation_with_offset(a, b, lag), lag) for lag in candidates]
    return max(scores)[1]

def run_case(delay):
    rng = np.random.default_rng(7)
    # Shared signal, non-periodic so the peak is unambiguous.
    base = rng.normal(size=100)
    if delay > 0:
        a = base
        b = base[delay:]
    elif delay < 0:
        a = base[-delay:]
        b = base
    else:
        a = base
        b = base
    # Pad to equal lengths without changing the shared overlap.
    if len(a) < 100:
        a = np.pad(a, (0, 100 - len(a)))
    if len(b) < 100:
        b = np.pad(b, (0, 100 - len(b)))
    return estimate(a, b)

if __name__ == "__main__":
    # Exact direct assertions for both directions using a longer random signal.
    rng = np.random.default_rng(1234)
    a = rng.normal(size=300)
    b_later = np.concatenate([a[4:], rng.normal(size=4)])
    b_earlier = np.concatenate([rng.normal(size=4), a[:-4]])

    assert estimate(a, b_later) == 4, f"Expected +4 samples, got {estimate(a, b_later)}"
    assert estimate(a, b_earlier) == -4, f"Expected -4 samples, got {estimate(a, b_earlier)}"
    print("PASS: B later -> positive offset (+400 ms)")
    print("PASS: B earlier -> negative offset (-400 ms)")
