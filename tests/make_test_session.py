"""Build a 100 s stereo test session from real call excerpts in noise shaped like the recordings.

Writes data/synthetic/recording_synthetic-0N.wav and call_times.csv (absolute samples, half-open).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import stft

FS_HZ = 48_000
FILE_LENGTHS_S = [40, 25, 35]  # unequal, joins at 40 s and 65 s
SOURCE = Path("old/cluster_wavs/kmeans")
OUT = Path("data/synthetic")
DC_OFFSET = -0.23  # measured in the excerpts; larger than the hiss calls, so keep it in the test
NOISE_RMS = 0.005  # 10th percentile of 10 ms RMS in cluster_002

# excerpts picked by eye from spectrograms: (file, start_s, stop_s)
EXCERPTS = {
    "long_hiss": ("cluster_000.wav", 4.00, 5.20),
    "short_hiss": ("cluster_001.wav", 7.05, 7.80),
    "chirps_a": ("cluster_003.wav", 5.00, 6.00),
    "chirps_b": ("cluster_004.wav", 5.00, 5.45),
}
# (onset_s, excerpt, gain); three calls straddle a file join or the 60 s chunk edge
CALLS = [
    (5.0, "long_hiss", 1.0), (12.0, "chirps_a", 1.0), (20.0, "short_hiss", 1.0),
    (28.0, "chirps_b", 0.3), (39.5, "chirps_a", 0.7), (50.0, "long_hiss", 2.0),
    (59.6, "short_hiss", 1.0), (64.8, "chirps_b", 1.0), (75.0, "short_hiss", 0.3),
    (90.0, "chirps_a", 0.2),
]


def shaped_noise(n_samples, rng):
    """(n_samples,) noise with the quiet-frame spectrum of cluster_002, the quietest cluster."""
    quiet, _ = sf.read(SOURCE / "cluster_002.wav")
    freqs_hz, _, Z = stft(quiet - quiet.mean(), FS_HZ, nperseg=2048)
    # 10th percentile over time: excerpts are nearly all call, so the median would include calls
    floor = np.percentile(np.abs(Z), 10, axis=1)
    spectrum = np.fft.rfft(rng.standard_normal(n_samples))
    spectrum *= np.interp(np.fft.rfftfreq(n_samples, 1 / FS_HZ), freqs_hz, floor)
    noise = np.fft.irfft(spectrum, n_samples)
    return noise / noise.std() * NOISE_RMS


rng = np.random.default_rng(0)
n_samples = sum(FILE_LENGTHS_S) * FS_HZ
session = np.column_stack([shaped_noise(n_samples, rng), shaped_noise(n_samples, rng)])

rows = []
fade = np.linspace(0, 1, 240)  # 5 ms, avoids clicks at the cut points
for onset_s, name, gain in CALLS:
    file, start_s, stop_s = EXCERPTS[name]
    call, _ = sf.read(SOURCE / file, start=round(start_s * FS_HZ), stop=round(stop_s * FS_HZ))
    call -= call.mean()
    call[:240] *= fade
    call[-240:] *= fade[::-1]
    start = round(onset_s * FS_HZ)
    stop = start + len(call)
    session[start:stop, 0] += gain * call
    # right mic: 10 samples (0.2 ms) later and quieter, so averaging L/R would comb filter
    session[start + 10:stop + 10, 1] += 0.6 * gain * call
    rows.append((start, stop, name, gain))

session += DC_OFFSET
if np.abs(session).max() >= 1:
    raise ValueError("test session clips")

OUT.mkdir(parents=True, exist_ok=True)
edges = np.cumsum([0] + FILE_LENGTHS_S) * FS_HZ
for i in range(len(FILE_LENGTHS_S)):
    sf.write(OUT / f"recording_synthetic-{i + 1:02d}.wav", session[edges[i]:edges[i + 1]], FS_HZ, subtype="PCM_32")
pd.DataFrame(rows, columns=["start_sample", "stop_sample", "excerpt", "gain"]).to_csv(OUT / "call_times.csv", index=False)
