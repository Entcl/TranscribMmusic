import wave
import numpy as np


# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")
def rd(p):
    w = wave.open(p, 'rb')
    n = w.getnframes()
    ch = w.getnchannels()
    sr = w.getframerate()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)
    return a.astype(np.float32).mean(1) / 32768., sr


def nxcorr(a, b, maxlag=6000):
    a = a - a.mean()
    b = b - b.mean()
    na = np.linalg.norm(a) + 1e-12
    nb = np.linalg.norm(b) + 1e-12
    best = (-9.0, 0)
    for lag in range(-maxlag, maxlag + 1):
        if lag >= 0:
            x, y = a[lag:], b[:len(b) - lag]
        else:
            x, y = a[:len(a) + lag], b[-lag:]
        n = min(len(x), len(y))
        if n < 1000:
            continue
        v = float(np.dot(x[:n], y[:n]))
        if abs(v) > abs(best[0]):
            best = (v, lag)
    return best[0] / (na * nb), best[1]


m, sr = rd(_os.path.join(_DATA, "abc_orig_v3b_v5.wav"))
v3b, _ = rd(_os.path.join(_DATA, "1m34-2m03transcription_rhythm_v3b.wav"))
v5, _ = rd(_os.path.join(_DATA, "1m34-2m03transcription_rhythm_v5.wav"))

segs = {'S1': (0, 26.2), 'S2': (28.6, 53.2), 'S3': (56.7, 80.1)}
for nm, (t0, t1) in segs.items():
    A = m[int(t0 * sr):int(t1 * sr)]
    probe = A[int(1.0 * sr):int(9.0 * sr)]
    for nm2, B in [('v3b', v3b), ('v5', v5)]:
        c, lag = nxcorr(probe, B[:int(12 * sr)], 5000)
        print(f'{nm} vs {nm2}: xcorr {c:.4f} lag {lag} ({lag / sr * 1000:.1f} ms)')
